"""Upload to the Hugging Face Hub privately, verify the bytes, and audit visibility.

No function here makes a repository public or changes its visibility; releasing
is a separate, deliberate act. Pass an ``huggingface_hub.HfApi`` instance (install
the ``hub`` extra). Importing this module does not import that package.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import hash_file
from .exceptions import IntegrityError, VisibilityError

# Formats whose bytes are not text. Everything else is scanned unless it holds a NUL byte.
_BINARY_SUFFIXES = set(
    ".safetensors .bin .pt .pth .ckpt .gguf .onnx .h5 .msgpack .npy .npz .parquet .arrow "
    ".zip .gz .tar .png .jpg .jpeg .webp .gif .mp3 .mp4 .wav .pdf".split()
)
_PRIVATE_PATTERNS = {
    "huggingface token": re.compile(r"\bhf_[A-Za-z0-9]{24,}\b"),
    "api key": re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "email address": re.compile(r"(?<![\w.+%-])[A-Za-z0-9_.+%-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])"),
    "user folder path": re.compile(r"(?:[A-Za-z]:[\\/]+Users|/Users|/home)[\\/]+[^\\/\s\"']+"),
}
_PLACEHOLDER_DOMAINS = ("@example.com", "@example.org", "@example.net", "@users.noreply.github.com")


@dataclass(frozen=True)
class UploadReceipt:
    repo_id: str
    files: tuple[str, ...]
    uploaded: bool


@dataclass(frozen=True)
class Visibility:
    repo_id: str
    exists: bool
    private: bool | None
    visible_without_token: bool


def find_private_details(text: str, *, allow: Collection[str] = ()) -> list[tuple[str, str]]:
    """Return ``(kind, match)`` pairs for things that should not be published.

    A bounded pattern scan, not a proof of safety. Exact strings in ``allow``
    (a public contact address, say) are ignored.
    """
    findings = []
    for kind, pattern in _PRIVATE_PATTERNS.items():
        for match in pattern.finditer(text):
            value = match.group()
            if value in allow or (kind == "email address" and value.lower().endswith(_PLACEHOLDER_DOMAINS)):
                continue
            findings.append((kind, value))
    return findings


def _local_files(folder: Path) -> list[str]:
    names = []
    for path in folder.rglob("*"):
        parts = path.relative_to(folder).parts
        if ".git" in parts or (".cache", "huggingface") in zip(parts, parts[1:]):
            continue  # upload_folder skips these, so there is nothing to verify
        if path.is_symlink():
            raise IntegrityError(f"refusing to upload a symbolic link: {path.name}")
        if path.is_file():
            names.append(path.relative_to(folder).as_posix())
    if not names:
        raise ValueError("the folder holds no files to upload")
    return sorted(names)  # the same order on every platform


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _scan_file(path: Path, allow: Collection[str]) -> set[str]:
    """Kinds of private detail found in one file, read line by line."""
    if path.suffix.lower() in _BINARY_SUFFIXES:
        return set()
    with path.open("rb") as handle:
        if b"\0" in handle.read(8192):
            return set()
    with path.open(encoding="utf-8", errors="replace") as handle:
        return {kind for line in handle for kind, _ in find_private_details(line, allow=allow)}


def remote_mismatches(api: Any, repo_id: str, folder: str | Path, *, repo_type: str = "model") -> list[str]:
    """Names of files in ``folder`` that are missing or different on the Hub."""
    root = Path(folder)
    names = _local_files(root)
    remote = {item.path: item for item in api.get_paths_info(repo_id, names, repo_type=repo_type)}
    different = []
    for name in names:
        item = remote.get(name)
        if item is None:
            different.append(name)
            continue
        large = getattr(item, "lfs", None)
        same = (
            large.sha256 == hash_file(root / name) if large else item.blob_id == _git_blob_sha1(root / name)
        )
        if not same:
            different.append(name)
    return different


def upload_private(
    api: Any,
    repo_id: str,
    folder: str | Path,
    *,
    commit_message: str,
    repo_type: str = "model",
    space_sdk: str | None = None,
    allow: Collection[str] = (),
    skip_scan: Collection[str] = (),
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> UploadReceipt:
    """Upload ``folder`` to a private repository and verify every file by hash.

    Raises :class:`VisibilityError` if the repository already exists and is not
    private, and ``ValueError`` if a text file holds something that looks
    private. A new Space also needs ``space_sdk``. Name a file in ``skip_scan`` to upload it unscanned, for example a
    dataset of public web text. Already matching repositories are left untouched.
    """
    if attempts < 1:
        raise ValueError("attempts must be positive")
    root = Path(folder)
    names = _local_files(root)
    for name in names:
        if name in skip_scan:
            continue
        kinds = _scan_file(root / name, allow)
        if kinds:
            raise ValueError(f"{name} appears to hold private details ({', '.join(sorted(kinds))})")
    # the client rejects creating a Space without an SDK even if it exists, so ask first
    if not api.repo_exists(repo_id, repo_type=repo_type):
        options: dict[str, Any] = {}
        if repo_type == "space":
            if space_sdk is None:
                raise ValueError("creating a Space needs space_sdk, for example 'gradio'")
            options["space_sdk"] = space_sdk
        api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True, **options)
    if api.repo_info(repo_id, repo_type=repo_type).private is not True:
        raise VisibilityError(f"{repo_id} exists and is not private; nothing was uploaded")
    uploaded = False
    for attempt in range(1, attempts + 1):
        try:
            if remote_mismatches(api, repo_id, root, repo_type=repo_type):
                api.upload_folder(
                    repo_id=repo_id, folder_path=str(root), repo_type=repo_type, commit_message=commit_message
                )
                uploaded = True
            different = remote_mismatches(api, repo_id, root, repo_type=repo_type)
            if different:
                raise IntegrityError(f"the Hub copy differs after upload: {', '.join(different[:5])}")
            return UploadReceipt(repo_id, tuple(names), uploaded)
        except Exception:
            if attempt == attempts:
                raise
            sleep(20.0 * attempt)
    raise AssertionError("unreachable")


def visibility_report(
    repo_ids: Sequence[str], *, api: Any, anonymous_api: Any, repo_type: str = "model"
) -> list[Visibility]:
    """Read-only audit of who can see each repository.

    ``anonymous_api`` must be built with ``token=False``; it is what a stranger
    sees. Only read requests are made.
    """
    report = []
    for repo_id in repo_ids:
        exists = api.repo_exists(repo_id, repo_type=repo_type)
        private = api.repo_info(repo_id, repo_type=repo_type).private if exists else None
        public = anonymous_api.repo_exists(repo_id, repo_type=repo_type)
        report.append(Visibility(repo_id, exists, private, public))
    return report
