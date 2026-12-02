"""Required, verified Hugging Face persistence with SDK-cache-compatible reads.

This module never loads a model. The notebook supplies an existing runtime
token before GPU setup. A successful local save is not a successful publication.
"""
from __future__ import annotations
import contextlib
import getpass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import tempfile
import time
from urllib.parse import urlsplit, urlunsplit

SCHEMA = "rl43d-hub-v5.0"
DEFAULT_OWNER = "TimeLordRaps"
RELEASE_REPO = "TimeLordRaps/Qwen3.5-9B-3D-AGENT"
MAX_METADATA_BYTES = 64 * 1024 * 1024
MAX_WEIGHT_FILE_BYTES = 32 * 1024 * 1024 * 1024
MAX_WEIGHT_TOTAL_BYTES = 64 * 1024 * 1024 * 1024
MODEL_NAMES = {
    "adapter_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt",
    "merges.txt", "tokenizer.model", "spiece.model", "preprocessor_config.json",
    "processor_config.json", "generation_config.json", "generation_contract.json",
    "chat_template.json", "chat_template.jinja", "adapter_model.safetensors.index.json",
    "experiment_config.json", "training_metadata.json", "stage_statuses.json",
}
REPORT_NAMES = {"RUN_REPORT.json", "RUN_REPORT.txt", "initialization.json",
                "portable_diagnostics.json", "setup_status.json", "generation_summary.json"}
HUB_RETRY_ATTEMPTS = 5
HUB_EXCEPTION_CHAIN_LIMIT = 12


class HubPersistenceError(RuntimeError):
    """A required durable write or its verification did not complete."""


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _redact(value):
    if isinstance(value, dict):
        return {str(k): "[REDACTED]" if re.fullmatch(
            r"(?:token|hf_?token|access_?token|auth_?token|api_?key|authorization|password|secret|credentials?)",
            str(k), re.I) else _redact(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_redact(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        value = re.sub(r"\bhf_[A-Za-z0-9]{8,}\b", "[REDACTED_HF_TOKEN]", value)
        return re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED]", value)
    return value


def _diagnostic_text(value, limit):
    """Sanitize exception text without persisting signed URL query values."""
    text = str(value)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        token = os.environ.get(name)
        if token:
            text = text.replace(token, "[REDACTED_TOKEN]")
    text = str(_redact(text))
    def sanitize_url(match):
        raw = match.group(0)
        try:
            parsed = urlsplit(raw)
            authority = parsed.netloc.rsplit("@", 1)[-1]
            clean = urlunsplit((parsed.scheme, authority, parsed.path, "", ""))
            return clean + ("?[REDACTED_QUERY]" if parsed.query else "") + ("#[REDACTED_FRAGMENT]" if parsed.fragment else "")
        except ValueError:
            return "[REDACTED_URL]"
    text = re.sub(r"https?://[^\s<>\"']+", sanitize_url, text, flags=re.I)
    return text[:limit]


def safe_error(exc):
    if isinstance(exc,BaseException):
        return safe_error_chain(exc,4000)
    text=str(exc)
    return _diagnostic_text(text,24000 if text.startswith('Traceback (most recent call last):') else 1800)


def _exception_chain(exc):
    """Follow Python's displayed causal chain with a finite cycle/depth bound."""
    chain, seen = [], set()
    current = exc
    while isinstance(current, BaseException):
        if id(current) in seen or len(chain) >= HUB_EXCEPTION_CHAIN_LIMIT:
            return chain, True
        chain.append(current); seen.add(id(current))
        cause = current.__cause__
        current = cause if cause is not None else (None if current.__suppress_context__ else current.__context__)
    return chain, False


def safe_error_chain(exc, limit=4000):
    """Return a bounded, sanitized chain for saved reports and live progress."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 24000:
        raise ValueError("Diagnostic chain limit must be between 1 and 24000 characters.")
    chain, bounded = _exception_chain(exc)
    parts = [type(item).__name__ + ": " + _diagnostic_text(item, 800) for item in chain]
    if bounded:
        parts.append("[exception chain cycle or depth limit]")
    return " <- caused by: ".join(parts)[:limit]


def _is_transient_transport_error(exc):
    """Retry transport failures even when the SDK wraps them in ValueError.

    Explicit permission, identity, configuration and integrity failures take
    precedence over any older transport error in the same causal chain.
    """
    chain, bounded = _exception_chain(exc)
    if bounded:
        return False
    transient = False
    permanent_names = {"GatedRepoError", "RepositoryNotFoundError", "RevisionNotFoundError",
        "RemoteEntryNotFoundError", "HFValidationError", "OfflineModeIsEnabled",
        "FileMetadataError", "SSLCertVerificationError", "CertificateError", "InvalidURL", "InvalidHeader",
        "UnsupportedProtocol", "LocalProtocolError", "TooManyRedirects"}
    transport_names = {"Timeout", "TimeoutError", "TimeoutException", "TransportError", "ConnectionError",
        "ConnectTimeoutError", "ReadTimeoutError", "NewConnectionError", "ProtocolError"}
    for item in chain:
        names = {kind.__name__ for kind in type(item).__mro__}
        local_cache_miss = "LocalEntryNotFoundError" in names
        missing_file = isinstance(item, FileNotFoundError) or "EntryNotFoundError" in names
        if isinstance(item, (HubPersistenceError, PermissionError)) or names & permanent_names or (missing_file and not local_cache_miss):
            return False
        status = _field(getattr(item, "response", None), "status_code")
        if isinstance(status, int) and not isinstance(status, bool):
            if status in {408, 429} or 500 <= status <= 599:
                transient = True
            elif 400 <= status <= 499:
                return False
        if isinstance(item, (TimeoutError, ConnectionError)) or names & transport_names:
            transient = True
    return transient


def _json_bytes(value):
    return (json.dumps(_redact(value), sort_keys=True, ensure_ascii=False,
                       allow_nan=False, indent=2) + "\n").encode("utf-8")


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_METADATA_BYTES:
        raise HubPersistenceError("Missing or invalid metadata file: " + path.name)
    return json.loads(path.read_text(encoding="utf-8"))


def _read_downloaded_metadata(path, *, size, limit, name):
    """Read bounded SDK download bytes, following normal snapshot-to-blob links.

    This path is returned by the authenticated download call. Its bytes still
    require a hash check by the caller. Local manifests and upload payloads use
    the separate, strict readers and continue to reject symbolic links.
    """
    if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= limit:
        raise HubPersistenceError("Remote metadata size exceeds its readback bound: " + name)
    try:
        # NONBLOCK prevents a nonregular cache entry from blocking before the
        # opened descriptor can be checked. It does not affect regular files.
        fd = os.open(Path(path), os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
                raise HubPersistenceError("Downloaded metadata is not a regular file of the expected size: " + name)
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(size + 1)
        finally:
            os.close(fd)
    except OSError as exc:
        raise HubPersistenceError("Downloaded metadata is unavailable: " + name + " (" + type(exc).__name__ + ").") from None
    if len(data) != size or len(data) > limit:
        raise HubPersistenceError("Downloaded metadata size mismatch: " + name)
    return data


def _read_remote_json(download, repo_id, filename, revision, item, *, limit, repo_type="model"):
    """Check immutable revision, size, remote content hash, then parse JSON."""
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?", revision):
        raise HubPersistenceError("Remote metadata requires an immutable commit identifier.")
    size = _field(item, "size")
    if _field(item, "rfilename") != filename or isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= limit:
        raise HubPersistenceError("The remote repository is not bound to this experiment run.")
    lfs = _field(item, "lfs")
    digest = _field(lfs, "sha256") if lfs else _field(item, "blob_id")
    if lfs:
        if _field(lfs, "size") != size or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise HubPersistenceError("Remote metadata has no verifiable LFS content hash: " + filename)
    elif not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?", digest):
        raise HubPersistenceError("Remote metadata has no verifiable Git content hash: " + filename)
    local = _retry(lambda: download(repo_id=repo_id, repo_type=repo_type, filename=filename,
                                   revision=revision, force_download=True))
    data = _read_downloaded_metadata(local, size=size, limit=limit, name=filename)
    if lfs:
        actual = hashlib.sha256(data).hexdigest()
    else:
        git_object = ("blob " + str(len(data)) + "\0").encode("ascii") + data
        actual = (hashlib.sha1(git_object) if len(digest) == 40 else hashlib.sha256(git_object)).hexdigest()
    if actual != digest.lower():
        raise HubPersistenceError("Downloaded metadata content hash mismatch: " + filename)
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_json_pairs)
    except (UnicodeError, ValueError):
        raise HubPersistenceError("Downloaded metadata is not valid UTF-8 JSON: " + filename) from None
    evidence = {"filename": filename, "revision": revision, "size": len(data),
                "content_sha256": hashlib.sha256(data).hexdigest(), "remote_hash_verified": True,
                "sdk_cache_path_is_symlink": Path(local).is_symlink()}
    return value, evidence


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_blob_sha1(path):
    path = Path(path)
    digest = hashlib.sha1(("blob " + str(path.stat().st_size) + "\0").encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(folder):
    result = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_symlink():
            raise HubPersistenceError("Publication payload may not contain symbolic links.")
        if path.is_file():
            relative = path.relative_to(folder).as_posix()
            result[relative] = {"size": path.stat().st_size, "sha256": _sha256(path),
                                "git_blob_sha1": _git_blob_sha1(path)}
    return result


def _retry(call, attempts=HUB_RETRY_ATTEMPTS):
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= 8:
        raise ValueError("Hub retry attempts must be between one and eight.")
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:
            if not _is_transient_transport_error(exc) or attempt + 1 == attempts:
                raise
            delay = min(30, 2 ** (attempt + 1))
            print("[Hub] Temporary transfer failure; retry " + str(attempt + 2) + "/" + str(attempts) +
                  " in " + str(delay) + "s: " + safe_error_chain(exc, 1400), flush=True)
            time.sleep(delay)


def _validate_config(config, output_dir):
    if config.get("hf_upload", True) is not True or config.get("hf_required", True) is not True:
        raise HubPersistenceError("V5 requires verified Hugging Face persistence; upload cannot be disabled.")
    if config.get("hf_private", True) is not True:
        raise HubPersistenceError("This notebook's automatic publication destination must be private.")
    owner = str(config.get("hf_owner", DEFAULT_OWNER))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", owner):
        raise HubPersistenceError("Invalid Hugging Face owner.")
    run_id = str(config.get("run_id") or Path(output_dir).name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise HubPersistenceError("Invalid experiment run identifier.")
    repo_id = str(config.get("hf_repo_id") or (owner + "/rl43d-qwen35-v5-" + run_id))
    pieces = repo_id.split("/")
    if len(pieces) != 2 or pieces[0].casefold() != owner.casefold() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", pieces[1]) or ".." in pieces[1] or "--" in pieces[1]:
        raise HubPersistenceError("The destination must be a valid repository in the authenticated owner's namespace.")
    return owner, run_id, repo_id


def _client(config, output_dir, interactive=False):
    owner, run_id, repo_id = _validate_config(config, output_dir)
    from huggingface_hub import HfApi, get_token, hf_hub_download
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            token = get_token()
        except Exception:
            token = None
    attempts = 2 if interactive else 1
    for attempt in range(attempts):
        if not token and interactive:
            token = getpass.getpass("Hugging Face write token for " + owner + " (hidden): ").strip()
        if not token:
            raise HubPersistenceError("A Hugging Face write token is required before training. Supply the Colab secret HF_TOKEN or the notebook's masked prompt.")
        api = HfApi(endpoint="https://huggingface.co", token=token)
        try:
            identity = _retry(lambda: api.whoami())
            if str(identity.get("name", "")).casefold() != owner.casefold():
                raise HubPersistenceError("The Hugging Face token must belong to " + owner + ".")
            role = ((identity.get("auth") or {}).get("accessToken") or {}).get("role")
            if role == "read":
                raise HubPersistenceError("The supplied token is read-only. A write-enabled token is required before training.")
            # Keep credentials in memory/environment only, including for a fresh worker process.
            os.environ["HF_TOKEN"] = token
            def download(**kwargs):
                return hf_hub_download(endpoint="https://huggingface.co", token=token, **kwargs)
            return api, download, owner, run_id, repo_id
        except Exception as exc:
            if attempt + 1 == attempts:
                raise HubPersistenceError("Hugging Face authentication failed: " + safe_error(exc)) from None
            print("[Hub] " + safe_error(exc), flush=True)
            token = None
    raise HubPersistenceError("Authentication did not finish.")


def _is_not_found(exc):
    return _field(getattr(exc, "response", None), "status_code") == 404 or type(exc).__name__ == "RepositoryNotFoundError"


def cache_config(config):
    value=dict(config)
    if config.get("hf_cache_repo_id"):
        value.update(hf_repo_id=config["hf_cache_repo_id"],hf_binding_filename="cache_hub_binding.json",
                     hf_private=True,hf_allow_existing_repo_adoption=False,hf_allow_existing_public=False)
    return value


def _binding_name(config):
    name=config.get("hf_binding_filename","hub_binding.json")
    if name not in {"hub_binding.json","cache_hub_binding.json"}:raise HubPersistenceError("Invalid local Hub binding filename.")
    return name


def _visibility_allowed(config, info):
    return _field(info,"private") is True or (config.get("hf_allow_existing_public") is True and
        config.get("hf_repo_id")==RELEASE_REPO and _field(info,"private") is False)


def _adoption_evidence(config,api,download,repo_id,info):
    if config.get("hf_allow_existing_repo_adoption") is not True or repo_id!=RELEASE_REPO:
        raise HubPersistenceError("Existing repository belongs to another run; automatic adoption was not explicitly configured for this destination.")
    files={_field(x,"rfilename"):x for x in (_field(info,"siblings") or [])}
    prior=None
    if "rl43d_run.json" in files:
        prior,_=_read_remote_json(download,repo_id,"rl43d_run.json",_field(info,"sha"),files["rl43d_run.json"],limit=1024*1024)
    if "adapter_config.json" in files:
        adapter,_=_read_remote_json(download,repo_id,"adapter_config.json",_field(info,"sha"),files["adapter_config.json"],limit=1024*1024)
        if adapter.get("peft_type")!="LORA" or adapter.get("base_model_name_or_path") not in {config["model_id"],"unsloth/Qwen3.5-9B"}:
            raise HubPersistenceError("The named destination's existing adapter is not the expected Qwen3.5-9B model.")
    elif "config.json" in files:
        model,_=_read_remote_json(download,repo_id,"config.json",_field(info,"sha"),files["config.json"],limit=1024*1024)
        if model.get("model_type")!="qwen3_5":raise HubPersistenceError("The named destination has an unrelated model architecture.")
    elif any(str(name).endswith(".safetensors") for name in files):
        raise HubPersistenceError("Existing destination weights have no recognized model/adapter configuration.")
    return {"schema":"rl43d-release-destination-adoption-v5.0","repo_id":repo_id,"previous_commit_sha":_field(info,"sha"),
        "previous_run_marker":prior,"new_run_id":config["run_id"],"previous_visibility_private":_field(info,"private"),
        "authority":"The user explicitly selected this model repository for the new complete model.",
        "preflight_changes_model_weights":False,"previous_files_retained_in_commit_history":True}


def preflight_campaign(config,output_dir,interactive=False):
    """Validate all three destinations before expensive curation/training."""
    if config.get("hf_cache_repo_id"):preflight_hub(cache_config(config),output_dir,interactive=interactive)
    binding=preflight_hub(config,output_dir,interactive=interactive)
    if config.get("hf_dataset_repo_id"):
        from v5_dataset_release import preflight_dataset
        preflight_dataset(config,output_dir)
    return binding


def _verify_files(api, download, repo_id, revision, expected, *, allowed_extras=None, repo_type="model", require_private=True):
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?", revision):
        raise HubPersistenceError("The Hub did not return an immutable commit identifier.")
    info = _retry(lambda: api.repo_info(repo_id=repo_id, repo_type=repo_type, revision=revision, files_metadata=True))
    if _field(info, "sha") != revision or (require_private and _field(info, "private") is not True):
        raise HubPersistenceError("Remote commit identity or private visibility verification failed.")
    remote = {_field(item, "rfilename"): item for item in (_field(info, "siblings") or [])}
    extras = set(remote) - set(expected) - {".gitattributes"}
    if allowed_extras is not None and not extras.issubset(set(allowed_extras)):
        raise HubPersistenceError("Remote repository contains unexpected files.")
    for name, record in expected.items():
        actual = remote.get(name)
        if actual is None or _field(actual, "size") != record["size"]:
            raise HubPersistenceError("Remote file missing or size mismatch: " + name)
        lfs = _field(actual, "lfs")
        if lfs:
            if _field(lfs, "sha256") != record["sha256"] or _field(lfs, "size") != record["size"]:
                raise HubPersistenceError("Remote LFS SHA-256 mismatch: " + name)
        elif name.endswith(".safetensors"):
            raise HubPersistenceError("Weight file has no verifiable LFS SHA-256 metadata: " + name)
        elif _field(actual, "blob_id") == record["git_blob_sha1"]:
            pass
        else:
            if record["size"] > MAX_METADATA_BYTES:
                raise HubPersistenceError("Metadata verification would exceed its readback bound.")
            local = _retry(lambda name=name: download(repo_id=repo_id, repo_type=repo_type, filename=name, revision=revision, force_download=True))
            data = _read_downloaded_metadata(local, size=record["size"], limit=MAX_METADATA_BYTES, name=name)
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise HubPersistenceError("Downloaded metadata SHA-256 mismatch: " + name)
    return info


def _marker(config, owner, run_id, repo_id):
    return {"schema": SCHEMA, "owner": owner, "run_id": run_id, "repo_id": repo_id,
            "model_id": str(config.get("model_id", "Qwen/Qwen3.5-9B")),
            "dataset_id": str(config.get("dataset_id", "ccore/ThreeJS-3D-Scenes")),
            "configured_context_limit": int(config.get("max_seq_length", 262144))}


def _remote_marker(api, download, repo_id, info, expected):
    files = {_field(item, "rfilename"): item for item in (_field(info, "siblings") or [])}
    item = files.get("rl43d_run.json")
    if item is None:
        raise HubPersistenceError("The remote repository is not bound to this experiment run.")
    value, evidence = _read_remote_json(download, repo_id, "rl43d_run.json", _field(info, "sha"), item, limit=1024 * 1024)
    if value != expected:
        raise HubPersistenceError("The remote run binding does not match this experiment.")
    return evidence


def _upload_verified(api, download, repo_id, folder, expected, *, message, previous_info, repo_type="model", require_private=True, delete_names=()):
    previous_names = {_field(item, "rfilename") for item in (_field(previous_info, "siblings") or [])}
    deleted=set(delete_names)
    if deleted & set(expected):raise HubPersistenceError("An upload cannot delete a required new artifact.")
    if not deleted.issubset(previous_names):raise HubPersistenceError("Deletion was not grounded in observed existing files.")
    kwargs = dict(repo_id=repo_id, repo_type=repo_type, folder_path=str(folder),
                  allow_patterns=sorted(expected), commit_message=message)
    if deleted:kwargs["delete_patterns"]=sorted(deleted)
    if _field(previous_info, "sha"):
        kwargs["parent_commit"] = _field(previous_info, "sha")
    try:
        commit = _retry(lambda: api.upload_folder(**kwargs))
        revision = _field(commit, "oid")
        _verify_files(api, download, repo_id, revision, expected, allowed_extras=previous_names-deleted,repo_type=repo_type,require_private=require_private)
        return revision
    except Exception as original:
        # A transport error can arrive after the server committed. A verified
        # readback of all intended bytes is the sole alternate success path.
        try:
            latest = _retry(lambda: api.repo_info(repo_id=repo_id, repo_type=repo_type, files_metadata=True))
            revision = _field(latest, "sha")
            _verify_files(api, download, repo_id, revision, expected, allowed_extras=previous_names-deleted,repo_type=repo_type,require_private=require_private)
            return revision
        except Exception:
            raise HubPersistenceError("Required Hub publication was not verified: " + safe_error(original)) from None


def preflight_hub(config, output_dir, interactive=False):
    """Verify an actual Hub write while preserving an existing audience."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hub_dir = output / "hub"
    hub_dir.mkdir(exist_ok=True)
    binding_name = _binding_name(config)
    prefix = "cache_" if binding_name.startswith("cache_") else ""
    try:
        api, download, owner, run_id, repo_id = _client(config, output, interactive=interactive)
        marker = _marker(config, owner, run_id, repo_id)
        try:
            info = _retry(lambda: api.repo_info(repo_id=repo_id, repo_type="model", files_metadata=True))
        except Exception as exc:
            if not _is_not_found(exc):
                raise
            _retry(lambda: api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True))
            info = _retry(lambda: api.repo_info(repo_id=repo_id, repo_type="model", files_metadata=True))
        if not _visibility_allowed(config, info):
            raise HubPersistenceError("This destination must be private; only the explicitly selected release repository may already be public. Existing audience will not be changed.")
        existing = {_field(item, "rfilename") for item in (_field(info, "siblings") or [])} - {".gitattributes"}
        adoption = None
        if existing:
            try:
                _remote_marker(api, download, repo_id, info, marker)
            except HubPersistenceError:
                adoption = _adoption_evidence(config, api, download, repo_id, info)
        # Explicit write access plus a byte-verified commit prevents hours of
        # training with a read-only or incorrectly scoped credential.
        if callable(getattr(api, "auth_check", None)):
            try:
                api.auth_check(repo_id=repo_id, repo_type="model", write=True)
            except TypeError:
                pass  # Older clients lack write=; actual upload below is mandatory.
        with tempfile.TemporaryDirectory(prefix="preflight_", dir=hub_dir) as temporary:
            folder = Path(temporary)
            _write_json(folder / "rl43d_run.json", marker)
            _write_json(folder / "hub_preflight.json", {
                **marker, "status": "write_probe", "probe_time_unix_ns": time.time_ns(),
                "purpose": "Verify durable write access before GPU training begins"})
            if adoption:
                _write_json(folder / "release_history" / ("adoption_" + run_id + ".json"), adoption)
            expected = _inventory(folder)
            revision = _upload_verified(api, download, repo_id, folder, expected,
                message="Verify RL43D V5 write access before training", previous_info=info,
                require_private=_field(info, "private") is True)
        # Exercise the same SDK cache/readback path used by the fresh worker
        # before any GPU setup. Small Git metadata may otherwise verify from
        # server hashes alone without exposing a local cache integration bug.
        written_info = _retry(lambda: api.repo_info(repo_id=repo_id, repo_type="model", revision=revision, files_metadata=True))
        marker_readback = _remote_marker(api, download, repo_id, written_info, marker)
        binding = {**marker, "status": "PREFLIGHT_VERIFIED", "verified": True, "private": _field(written_info, "private"),
                   "repo_url": "https://huggingface.co/" + repo_id,
                   "preflight_commit": revision, "marker_readback": marker_readback,
                   "adoption": adoption,
                   "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _write_json(output / binding_name, binding)
        _write_json(hub_dir / (prefix + "preflight_receipt.json"), binding)
        print("[Hub] PREFLIGHT_VERIFIED " + binding["repo_url"] + " @ " + revision, flush=True)
        return binding
    except Exception as exc:
        failure = {"status": "PREFLIGHT_FAILED", "verified": False, "error": safe_error(exc)}
        _write_json(hub_dir / (prefix + "preflight_failure.json"), failure)
        # A retry with revoked credentials must not leave an older local
        # verified binding available for an accidental continuation.
        with contextlib.suppress(FileNotFoundError):
            (output / binding_name).unlink()
        raise HubPersistenceError("Training cannot start without verified Hub write access. " + safe_error(exc)) from None


def _model_file_allowed(name):
    path = PurePosixPath(name)
    if name in MODEL_NAMES:
        return True
    if len(path.parts) == 1 and re.fullmatch(r"adapter_model(?:-\d{5}-of-\d{5})?\.safetensors", name):
        return True
    return len(path.parts) == 2 and path.parts[0] == "chat_templates" and bool(re.fullmatch(r"[A-Za-z0-9_.-]+\.jinja", path.name))


def _unique_json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise HubPersistenceError("Duplicate key in safetensors metadata.")
        result[key] = value
    return result


def _validate_safetensors(path):
    """Check a bounded safetensors header and every byte range without torch."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise HubPersistenceError("Weights must be a regular safetensors file.")
    size = path.stat().st_size
    if not 16 < size <= MAX_WEIGHT_FILE_BYTES:
        raise HubPersistenceError("Empty or oversized safetensors file: " + path.name)
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if not 2 <= length <= min(16 * 1024 * 1024, size - 8):
            raise HubPersistenceError("Invalid safetensors header length: " + path.name)
        try:
            header = json.loads(stream.read(length), object_pairs_hook=_unique_json_pairs)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HubPersistenceError("Invalid safetensors header: " + path.name) from exc
    if not isinstance(header, dict) or len(header) > 100001:
        raise HubPersistenceError("Invalid or excessive safetensors tensor metadata.")
    widths = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
              "I32": 4, "U32": 4, "I64": 8, "U64": 8, "F16": 2,
              "BF16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1,
              "F8_E5M2": 1, "F8_E4M3FN": 1, "F8_E8M0": 1}
    regions = []
    names = set()
    elements = 0
    payload_bytes = size - 8 - length
    for name, tensor in header.items():
        if name == "__metadata__":
            if not isinstance(tensor, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in tensor.items()):
                raise HubPersistenceError("Safetensors metadata must contain string values.")
            continue
        if not isinstance(name, str) or not name or not isinstance(tensor, dict) or tensor.get("dtype") not in widths:
            raise HubPersistenceError("Invalid tensor name or unsupported safetensors dtype.")
        shape = tensor.get("shape")
        offsets = tensor.get("data_offsets")
        if not isinstance(shape, list) or len(shape) > 16 or any(type(n) is not int or n < 0 or n > MAX_WEIGHT_FILE_BYTES for n in shape):
            raise HubPersistenceError("Invalid safetensors tensor shape.")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
            raise HubPersistenceError("Invalid safetensors byte offsets.")
        start, end = offsets
        count = math.prod(shape)
        if start < 0 or end < start or end > payload_bytes or end - start != count * widths[tensor["dtype"]]:
            raise HubPersistenceError("Safetensors shape or byte range is incomplete: " + path.name)
        names.add(name)
        regions.append((start, end))
        elements += count
    cursor = 0
    for start, end in sorted(regions):
        if start != cursor:
            raise HubPersistenceError("Safetensors byte ranges overlap or contain gaps.")
        cursor = end
    if cursor != payload_bytes or not elements or not names:
        raise HubPersistenceError("Safetensors file has missing data, trailing bytes, or no tensor elements.")
    return {"size": size, "tensor_count": len(names), "tensor_elements": elements, "tensor_names": names}


def _validate_checkpoint_weights(source, weights):
    if not weights or len(weights) > 256:
        raise HubPersistenceError("Checkpoint has no safe-serialized adapter weights or too many shards.")
    details = {path.name: _validate_safetensors(path) for path in weights}
    if sum(item["size"] for item in details.values()) > MAX_WEIGHT_TOTAL_BYTES:
        raise HubPersistenceError("Checkpoint exceeds its total weight-size bound.")
    names = set()
    for item in details.values():
        if names.intersection(item["tensor_names"]):
            raise HubPersistenceError("A tensor name appears in more than one weight shard.")
        names.update(item["tensor_names"])
    weight_names = set(details)
    index_path = Path(source) / "adapter_model.safetensors.index.json"
    if weight_names == {"adapter_model.safetensors"}:
        if index_path.exists():
            raise HubPersistenceError("A single-file adapter unexpectedly also contains a shard index.")
    else:
        if "adapter_model.safetensors" in weight_names or not index_path.is_file():
            raise HubPersistenceError("Sharded adapter requires an unambiguous complete index.")
        index = _read_json(index_path)
        mapping = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(mapping, dict) or set(mapping) != names or set(mapping.values()) != weight_names:
            raise HubPersistenceError("Safetensors shard index does not cover the actual weights.")
        for tensor, filename in mapping.items():
            if tensor not in details[filename]["tensor_names"]:
                raise HubPersistenceError("Safetensors shard index points to the wrong tensor file.")
    return details


def _checkpoint_readme(binding, stage, tag, metadata, weights):
    summary = _redact(metadata or {})
    # The card is deliberately evidence-limited. Later stages may be blocked,
    # and a checkpoint save cannot establish quality or full-context training.
    text = "---\nbase_model: " + binding["model_id"] + "\nlibrary_name: peft\ntags: [peft, lora, rl43d, experimental]\n---\n"
    text += "# RL43D V5 experiment adapter\n\n"
    text += "Run: `" + binding["run_id"] + "`. Saved stage: `" + str(stage) + "`; checkpoint: `" + str(tag) + "`.\n\n"
    text += "This repository contains a LoRA adapter and its tokenizer/processor artifacts. Load it with the base model `" + binding["model_id"] + "`.\n\n"
    text += "The configured context ceiling is " + str(binding["configured_context_limit"]) + " tokens. Actual exercised lengths and completed training stages are reported in the experiment evidence. A saved checkpoint does not establish a full-context backward pass, completed RL, or improved model quality.\n\n"
    text += "Dataset: `" + binding["dataset_id"] + "`. The shared response contract is a complete HTML document following the original reasoning when supplied. Language adapters are trained while the vision encoder remains frozen. The separate fixed Qwen/Qwen3.8-27B model screens rendered data and evaluates outputs; its scores are proxy assessments.\n\n"
    text += "Every checkpoint publication is verified against its immutable Hub commit. Prior versions remain accessible by the commit identifiers in the local and uploaded publication index.\n\n"
    text += "See `checkpoint_metadata.json`, `checkpoint_manifest.json`, and available files under `reports/` for observed execution evidence.\n"
    return text


FULL_MODEL_NAMES = (MODEL_NAMES - {"adapter_config.json", "adapter_model.safetensors.index.json"}) | {
    "config.json", "model.safetensors.index.json", "full_model_export.json",
    "video_preprocessor_config.json", "processor_chat_template.json", "LICENSE", "NOTICE"}


def _full_model_file_allowed(name):
    path = PurePosixPath(name)
    if name in FULL_MODEL_NAMES:
        return True
    if len(path.parts) == 1 and re.fullmatch(r"model(?:-\d{5}-of-\d{5})?\.safetensors", name):
        return True
    return len(path.parts) == 2 and path.parts[0] == "chat_templates" and bool(re.fullmatch(r"[A-Za-z0-9_.-]+\.jinja", path.name))


def _validate_full_model(source):
    """Require actual complete multimodal weights, not an adapter renamed as a model."""
    source = Path(source)
    if source.is_symlink() or not source.is_dir():
        raise HubPersistenceError("Full model directory is unavailable.")
    if any(p.name.startswith("adapter_") for p in source.iterdir()):
        raise HubPersistenceError("A full model export may not contain adapter artifacts.")
    config = _read_json(source / "config.json")
    if config.get("model_type") != "qwen3_5" or not config.get("vision_config") or not config.get("text_config"):
        raise HubPersistenceError("Full model must retain Qwen3.5 text and vision configurations.")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (source / name).is_file():
            raise HubPersistenceError("Full export is missing " + name)
    if not any((source / name).is_file() for name in ("preprocessor_config.json", "processor_config.json")):
        raise HubPersistenceError("Full export is missing its image processor configuration.")
    weights = [p for p in source.iterdir() if p.name.endswith(".safetensors") and _full_model_file_allowed(p.name)]
    if not weights or len(weights) > 256:
        raise HubPersistenceError("Full export has no recognized safe-serialized model weights.")
    details = {p.name: _validate_safetensors(p) for p in weights}
    total_bytes = sum(item["size"] for item in details.values())
    total_elements = sum(item["tensor_elements"] for item in details.values())
    if not 10 * 1024**3 < total_bytes <= MAX_WEIGHT_TOTAL_BYTES or total_elements < 5_000_000_000:
        raise HubPersistenceError("Full BF16 9B export has an implausibly small or excessive tensor payload.")
    names = set()
    for item in details.values():
        if names.intersection(item["tensor_names"]):
            raise HubPersistenceError("Full model has a tensor duplicated across shards.")
        names.update(item["tensor_names"])
    if any("lora_" in name.lower() or name.startswith("base_model.model.") for name in names):
        raise HubPersistenceError("Unmerged PEFT tensor names remain in the full export.")
    if not any("visual." in name for name in names) or not any("embed_tokens.weight" in name for name in names):
        raise HubPersistenceError("Full export must contain both vision and language weights.")
    index_path = source / "model.safetensors.index.json"
    if set(details) == {"model.safetensors"}:
        if index_path.exists():
            raise HubPersistenceError("Single-file full export unexpectedly contains a shard index.")
    else:
        if "model.safetensors" in details or not index_path.is_file():
            raise HubPersistenceError("Sharded full model needs an unambiguous index.")
        index = _read_json(index_path)
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict) or set(mapping) != names or set(mapping.values()) != set(details):
            raise HubPersistenceError("Full-model index does not cover the actual tensor shards.")
        if any(name not in details[file]["tensor_names"] for name, file in mapping.items()):
            raise HubPersistenceError("Full-model index points to the wrong shard.")
    evidence = _read_json(source / "full_model_export.json")
    for key in ("merge_verification", "reload_verification"):
        if not isinstance(evidence.get(key), dict) or evidence[key].get("verified") is not True:
            raise HubPersistenceError("Full-model publication requires successful " + key)
    return {"weight_bytes": total_bytes, "tensor_elements": total_elements,
            "tensor_count": len(names), "weight_files": sorted(details), "evidence": evidence}


class HubPublisher:
    """Publish verified private checkpoints or a complete release artifact."""

    def __init__(self, config, output_dir):
        self.config = dict(config)
        self.output_dir = Path(output_dir)
        self.hub_dir = self.output_dir / "hub"
        self.hub_dir.mkdir(parents=True, exist_ok=True)
        self.api, self.download, owner, run_id, self.repo_id = _client(config, output_dir)
        self.binding = _read_json(self.output_dir / _binding_name(config))
        expected = _marker(config, owner, run_id, self.repo_id)
        if not self.binding.get("verified") or self.binding.get("status") != "PREFLIGHT_VERIFIED" or any(self.binding.get(k) != v for k, v in expected.items()):
            raise HubPersistenceError("The required preflight binding is absent or does not match this run.")
        info = _retry(lambda: self.api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True))
        if not _visibility_allowed(self.config, info):
            raise HubPersistenceError("Hub destination visibility verification failed.")
        _remote_marker(self.api, self.download, self.repo_id, info, expected)
        self.index_path = self.hub_dir / "checkpoint_receipts.json"
        if self.index_path.exists():
            self.receipts = _read_json(self.index_path)
            if not isinstance(self.receipts, list):
                raise HubPersistenceError("Invalid checkpoint receipt index.")
        else:
            self.receipts = []

    def _latest(self):
        info = _retry(lambda: self.api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True))
        if not _visibility_allowed(self.config, info):
            raise HubPersistenceError("The publication repository no longer has an allowed visibility.")
        _remote_marker(self.api, self.download, self.repo_id, info,
                       _marker(self.config, self.binding["owner"], self.binding["run_id"], self.repo_id))
        return info

    def publish_checkpoint(self, path, *, stage, tag, metadata=None):
        source = Path(path)
        try:
            if source.is_symlink() or not source.is_dir():
                raise HubPersistenceError("Checkpoint directory is unavailable.")
            config = _read_json(source / "adapter_config.json")
            if not isinstance(config, dict) or config.get("peft_type") != "LORA":
                raise HubPersistenceError("Expected a saved LoRA adapter configuration.")
            weights = [p for p in source.iterdir() if p.is_file() and p.suffix == ".safetensors" and _model_file_allowed(p.name)]
            weight_details = _validate_checkpoint_weights(source, weights)
            previous_info = self._latest()
            previous_weights = {_field(item, "rfilename") for item in (_field(previous_info, "siblings") or [])
                                if str(_field(item, "rfilename", "")).endswith(".safetensors")}
            if previous_weights and previous_weights != set(weight_details):
                raise HubPersistenceError("Checkpoint weight-file layout changed; publication stopped to avoid leaving stale weight shards at the repository root.")
            with tempfile.TemporaryDirectory(prefix="publish_", dir=self.hub_dir) as temporary:
                folder = Path(temporary)
                for file in sorted(source.rglob("*")):
                    relative = file.relative_to(source).as_posix()
                    if not _model_file_allowed(relative):
                        continue
                    if file.is_symlink() or not file.is_file():
                        raise HubPersistenceError("Invalid checkpoint artifact: " + relative)
                    if not relative.endswith(".safetensors") and file.stat().st_size > MAX_METADATA_BYTES:
                        raise HubPersistenceError("Checkpoint metadata exceeds its size limit.")
                    target = folder / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if relative in {"generation_contract.json", "experiment_config.json", "training_metadata.json", "stage_statuses.json"}:
                        _write_json(target, _read_json(file))
                    else:
                        # Hard links avoid duplicating hundreds of MB while the
                        # training process is synchronously paused at checkpoint.
                        try:
                            os.link(file, target)
                        except OSError:
                            shutil.copyfile(file, target)
                observed = {"schema": SCHEMA, "run_id": self.binding["run_id"], "stage": str(stage), "tag": str(tag),
                            "observed_metadata": _redact(metadata or {})}
                _write_json(folder / "checkpoint_metadata.json", observed)
                _write_json(folder / "checkpoint_manifest.json", {"schema": SCHEMA, "run_id": self.binding["run_id"], "files": _inventory(folder)})
                _write_json(folder / "checkpoint_receipts.json", self.receipts)
                (folder / "README.md").write_text(_checkpoint_readme(self.binding, stage, tag, metadata, weights), encoding="utf-8")
                expected = _inventory(folder)
                revision = _upload_verified(self.api, self.download, self.repo_id, folder, expected,
                    message="Save RL43D V5 " + str(stage)[:80] + " / " + str(tag)[:80], previous_info=previous_info)
            receipt = {"schema": SCHEMA, "status": "CHECKPOINT_VERIFIED", "verified": True,
                       "run_id": self.binding["run_id"], "repo_id": self.repo_id, "repo_url": self.binding["repo_url"],
                       "stage": str(stage), "tag": str(tag), "commit_sha": revision,
                       "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": expected}
            self.receipts.append(receipt)
            _write_json(self.index_path, self.receipts)
            _write_json(self.hub_dir / "latest_checkpoint_receipt.json", receipt)
            print("[Hub] CHECKPOINT_VERIFIED " + str(stage) + "/" + str(tag) + " @ " + revision, flush=True)
            return receipt
        except Exception as exc:
            failure = {"status": "CHECKPOINT_UPLOAD_FAILED", "verified": False, "stage": str(stage), "tag": str(tag), "error": safe_error(exc)}
            _write_json(self.hub_dir / "checkpoint_failure.json", failure)
            raise HubPersistenceError("Required checkpoint upload failed; further training must stop. " + safe_error(exc)) from None

    def publish_full_model(self, path, metadata=None):
        """Atomically publish complete merged weights and remove stale adapter loaders."""
        source = Path(path)
        try:
            if self.repo_id != self.config.get("hf_repo_id") or self.config.get("hf_binding_filename") == "cache_hub_binding.json":
                raise HubPersistenceError("Full model export must use the selected release publisher.")
            details = _validate_full_model(source)
            observed = _redact(metadata or {})
            for key in ("merge_verification", "reload_verification"):
                if not isinstance(observed.get(key), dict) or observed[key].get("verified") is not True:
                    raise HubPersistenceError("The caller did not supply verified " + key)
            previous_info = self._latest()
            old_names = {_field(x, "rfilename") for x in (_field(previous_info, "siblings") or [])}
            with tempfile.TemporaryDirectory(prefix="full_model_", dir=self.hub_dir) as temporary:
                folder = Path(temporary)
                for file in sorted(source.rglob("*")):
                    relative = file.relative_to(source).as_posix()
                    if not _full_model_file_allowed(relative):
                        continue
                    if file.is_symlink() or not file.is_file():
                        raise HubPersistenceError("Invalid full-model artifact: " + relative)
                    if not relative.endswith(".safetensors") and file.stat().st_size > MAX_METADATA_BYTES:
                        raise HubPersistenceError("Full-model metadata exceeds its readback bound.")
                    target = folder / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if relative in {"experiment_config.json", "training_metadata.json", "full_model_export.json", "generation_contract.json"}:
                        _write_json(target, _read_json(file))
                    else:
                        try:
                            os.link(file, target)
                        except OSError:
                            shutil.copyfile(file, target)
                _write_json(folder / "full_model_manifest.json", {
                    "schema": SCHEMA, "run_id": self.binding["run_id"],
                    "artifact_kind": "complete_merged_model", "requires_peft_to_load": False,
                    "tensor_elements": details["tensor_elements"], "weight_bytes": details["weight_bytes"],
                    "files": _inventory(folder), "observed_metadata": observed})
                from v5_model_card import prepare_card_files
                prepare_card_files(folder, self.config, self.binding, self.output_dir,
                    stage="full_model_export", tag="selected_sft", metadata=observed)
                expected = _inventory(folder)
                stale = {name for name in old_names if name not in expected and (
                    re.fullmatch(r"adapter_(?:config\.json|model(?:-\d{5}-of-\d{5})?\.safetensors(?:\.index\.json)?)", str(name)) or
                    re.fullmatch(r"model(?:-\d{5}-of-\d{5})?\.safetensors(?:\.index\.json)?", str(name)) or
                    name in {"checkpoint_manifest.json", "checkpoint_metadata.json", "checkpoint_receipts.json"})}
                revision = _upload_verified(self.api, self.download, self.repo_id, folder, expected,
                    message="Publish complete merged Qwen3.5-9B model and reproducibility card", previous_info=previous_info,
                    require_private=_field(previous_info, "private") is True, delete_names=stale)
            receipt = {"schema": SCHEMA, "status": "FULL_MODEL_VERIFIED", "verified": True,
                "artifact_kind": "complete_merged_model", "requires_peft_to_load": False,
                "run_id": self.binding["run_id"], "repo_id": self.repo_id, "repo_url": self.binding["repo_url"],
                "commit_sha": revision, "files": expected, "weight_bytes": details["weight_bytes"],
                "tensor_elements": details["tensor_elements"], "observed_metadata": observed,
                "removed_stale_root_files": sorted(stale),
                "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            _write_json(self.hub_dir / "full_model_receipt.json", receipt)
            print("[Hub] FULL_MODEL_VERIFIED " + self.repo_id + " @ " + revision, flush=True)
            return receipt
        except Exception as exc:
            _write_json(self.hub_dir / "full_model_failure.json", {
                "status": "FULL_MODEL_UPLOAD_FAILED", "verified": False, "error": safe_error(exc)})
            raise HubPersistenceError("Complete model publication was not verified. " + safe_error(exc)) from None

    def publish_reports(self, metadata=None):
        """Publish the bounded final reports and latest verified checkpoint index."""
        try:
            with tempfile.TemporaryDirectory(prefix="reports_", dir=self.hub_dir) as temporary:
                folder = Path(temporary)
                for name in sorted(REPORT_NAMES):
                    source = self.output_dir / name
                    if not source.is_file() or source.is_symlink():
                        continue
                    if source.stat().st_size > MAX_METADATA_BYTES:
                        raise HubPersistenceError("Report exceeds its upload bound: " + name)
                    target = folder / "reports" / name
                    target.parent.mkdir(exist_ok=True)
                    if source.suffix == ".json":
                        _write_json(target, _read_json(source))
                    else:
                        target.write_text(str(_redact(source.read_text(encoding="utf-8"))), encoding="utf-8")
                full_receipt_path = self.hub_dir / "full_model_receipt.json"
                full_receipt = _read_json(full_receipt_path) if full_receipt_path.is_file() else None
                is_release = bool(full_receipt and full_receipt.get("verified") is True and full_receipt.get("repo_id") == self.repo_id)
                if is_release:
                    _write_json(folder / "reports" / "full_model_receipt.json", full_receipt)
                    from v5_model_card import prepare_card_files
                    prepare_card_files(folder, self.config, self.binding, self.output_dir,
                        stage="evaluation", tag="selected_sft", metadata=metadata, checkpoint_receipt=full_receipt)
                else:
                    _write_json(folder / "checkpoint_receipts.json", self.receipts)
                _write_json(folder / "reports" / "publication_status.json", {"schema": SCHEMA, "run_id": self.binding["run_id"],
                    "verified_checkpoint_count": len(self.receipts), "latest_checkpoint_commit": self.receipts[-1]["commit_sha"] if self.receipts else None,
                    "observed_metadata": _redact(metadata or {})})
                expected = _inventory(folder)
                latest = self._latest()
                revision = _upload_verified(self.api, self.download, self.repo_id, folder, expected,
                    message="Save RL43D V5 experiment reports and verified release evidence", previous_info=latest,
                    require_private=_field(latest, "private") is True)
            receipt = {"status": "REPORTS_VERIFIED", "verified": True, "repo_id": self.repo_id,
                       "repo_url": self.binding["repo_url"], "commit_sha": revision, "files": expected,
                       "latest_checkpoint_commit": self.receipts[-1]["commit_sha"] if self.receipts else None}
            _write_json(self.hub_dir / "reports_receipt.json", receipt)
            print("[Hub] REPORTS_VERIFIED @ " + revision, flush=True)
            return receipt
        except Exception as exc:
            _write_json(self.hub_dir / "reports_failure.json", {"status": "REPORTS_UPLOAD_FAILED", "verified": False, "error": safe_error(exc)})
            raise HubPersistenceError("Final report upload was not verified. " + safe_error(exc)) from None
