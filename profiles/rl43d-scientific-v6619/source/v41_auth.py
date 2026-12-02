"""Bounded, secret-safe Colab authentication for the complete RL43D notebook.

The masked Colab form uses public output.eval_js and a correlated reply. It
does not interpret arbitrary stdin/RPC dictionaries as credential strings.
"""
from __future__ import annotations
import getpass
import json
import os
from pathlib import Path
import re
import warnings

INPUT_SCHEMA = "rl43d.hf-token-input.v1"
TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{8,4096}\Z")


class CredentialInputError(ValueError):
    """A malformed or cancelled submission; never contains its value."""


class AuthenticationBlocked(RuntimeError):
    """Training remains blocked; .evidence contains sanitized metadata."""
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def normalize_token(value):
    """Accept text or this module's explicitly typed password-form reply."""
    if isinstance(value, dict):
        if value.get("schema") != INPUT_SCHEMA:
            raise CredentialInputError("Credential input returned an unexpected mapping, not token text. No mapping was used as a credential.")
        if value.get("status") == "cancelled":
            raise CredentialInputError("Credential entry was cancelled.")
        if value.get("status") == "timeout":
            raise CredentialInputError("The masked credential form timed out before submission.")
        if value.get("status") != "submitted" or set(value) != {"schema", "status", "value"}:
            raise CredentialInputError("The masked credential form returned an invalid response shape.")
        value = value["value"]
    if not isinstance(value, str):
        raise CredentialInputError("Credential input must return text; received " + type(value).__name__ + ".")
    token = value.strip()
    if not token:
        raise CredentialInputError("No Hugging Face token was supplied.")
    if not TOKEN_PATTERN.fullmatch(token):
        raise CredentialInputError("The value is not a Hugging Face token beginning with hf_. Supply the token value only.")
    return token


def safe_error(value, secrets=()):
    text = str(value)
    for secret in secrets:
        if isinstance(secret, str) and secret:
            text = text.replace(secret, "[REDACTED_HF_TOKEN]")
    return re.sub(r"\bhf_[A-Za-z0-9]{8,}\b", "[REDACTED_HF_TOKEN]", text)[:6000]


def credential_error(exc):
    """Only authentication/authorization errors justify another token prompt."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in {401, 403}:
        return True
    message = str(exc).casefold()
    return bool(re.search(r"\b(?:401|403)\b", message)) or any(marker in message for marker in (
        "unauthorized", "forbidden", "read-only", "read only",
        "invalid token", "invalid user token", "token must belong", "write-enabled token", "incorrect permissions",
        "correct permissions", "permission denied", "rights to create", "not authorized",
    ))


def _colab_modules():
    try:
        from google.colab import output, userdata
        return output, userdata
    except ImportError:
        return None, None


def _cached_token_without_colab_probe():
    """Read HF's token-path constant without a second Colab secret RPC."""
    from huggingface_hub import constants
    path = Path(constants.HF_TOKEN_PATH)
    if not path.is_file():
        return None
    if path.stat().st_size > 8192:
        raise CredentialInputError("The Hugging Face cached-token file has an unexpected size.")
    return path.read_text(encoding="utf-8")


def masked_colab_token(output, owner, *, timeout_seconds=300, access_mode='write'):
    """A password input whose value is cleared and never rendered as output."""
    script = r'''(async () => {
      const owner = __OWNER__;
      const schema = __SCHEMA__;
      const readOnly = __READ_ONLY__;
      const timeoutMs = __TIMEOUT__;
      return await new Promise((resolve) => {
        const box = document.createElement('form');
        box.style.cssText='padding:16px;border:2px solid #6658cc;border-radius:8px;max-width:620px;font-family:Arial,sans-serif';
        const heading=document.createElement('strong');
        heading.textContent='Hugging Face '+(readOnly?'read':'write')+' token for '+owner;
        const detail=document.createElement('p');
        detail.textContent=readOnly?'Enter a token that can read the existing private source evidence. Model releases and results are saved to Google Drive; Hugging Face write access is not required. Its value stays hidden.':'Run all is waiting here. Enter a token with write access to this run’s publication destinations and read access to its source evidence. Its value stays hidden.';
        const input=document.createElement('input');
        input.type='password'; input.autocomplete='off'; input.spellcheck=false;
        input.setAttribute('aria-label','Hugging Face '+(readOnly?'read':'write')+' token');
        input.placeholder='hf_…'; input.style.cssText='display:block;width:95%;padding:10px;margin:10px 0';
        const submit=document.createElement('button');
        submit.type='submit'; submit.textContent='Verify token and continue Run all';
        const cancel=document.createElement('button');
        cancel.type='button'; cancel.textContent='Cancel'; cancel.style.marginLeft='8px';
        box.append(heading,detail,input,submit,cancel); document.body.appendChild(box);
        let finished=false;
        let timer;
        const finish=(status,value) => {
          if(finished) return;
          finished=true; clearTimeout(timer);
          input.value=''; box.remove();
          resolve(status==='submitted' ? {schema,status,value} : {schema,status});
        };
        box.addEventListener('submit',(event)=>{event.preventDefault(); const value=input.value; finish('submitted',value);});
        cancel.addEventListener('click',()=>finish('cancelled'));
        timer=setTimeout(()=>finish('timeout'),timeoutMs);
        input.focus();
      });
    })()'''
    script = script.replace("__OWNER__", json.dumps(owner)).replace("__SCHEMA__", json.dumps(INPUT_SCHEMA)).replace("__TIMEOUT__", str(int(timeout_seconds * 1000))).replace("__READ_ONLY__", 'true' if access_mode == 'read' else 'false')
    return output.eval_js(script, timeout_sec=timeout_seconds + 15)


def authenticate_hub(config, output_dir, preflight, *, event_callback=None, max_attempts=3, access_mode='write',
                     _environment=None, _colab=None, _cache_reader=None, _prompt=None):
    """Return only a verified Hub preflight binding; block GPU work otherwise.

    Test injection arguments begin with an underscore. Tokens remain only in
    memory and HF_TOKEN for the fresh worker. Saved attempts never contain them.
    """
    if access_mode not in ('read', 'write'):
        raise ValueError('Access mode must be read or write.')
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be an integer from one to five.")
    if not callable(preflight):
        raise ValueError("A required Hub preflight function is unavailable.")
    owner = str(config.get("hf_owner", "TimeLordRaps"))
    environment = os.environ if _environment is None else _environment
    output, userdata = _colab_modules() if _colab is None else _colab
    cache_reader = _cached_token_without_colab_probe if _cache_reader is None else _cache_reader
    evidence = {"schema": "rl43d.authentication-attempts.v1", "owner": owner,
                "status": "acquiring_credential", "sources": [], "attempts": [],
                "credential_values_saved": False}
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    evidence_path = directory / "authentication_attempts.json"
    secrets = []

    def record(event):
        safe_event = {key: safe_error(value, secrets) if isinstance(value, str) else value for key, value in event.items()}
        if event_callback is not None:
            event_callback(dict(safe_event))
        evidence_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
        return safe_event

    def source_token(source, reader):
        try:
            raw = reader()
            if raw is None or raw == "":
                evidence["sources"].append({"source": source, "status": "unavailable"})
                record({"label": "credential_source", "source": source, "status": "unavailable"})
                return None
            token = normalize_token(raw)
            secrets.append(token)
            evidence["sources"].append({"source": source, "status": "acquired"})
            record({"label": "credential_source", "source": source, "status": "acquired"})
            return token
        except Exception as exc:
            reason = safe_error(exc, secrets)
            evidence["sources"].append({"source": source, "status": "unavailable", "error": reason})
            record({"label": "credential_source", "source": source, "status": "unavailable", "error": reason})
            print("[Hub authentication] " + source + " unavailable: " + reason, flush=True)
            return None

    token = None
    source = "masked_prompt"
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if environment.get(key):
            token = source_token("environment:" + key, lambda key=key: environment.get(key))
            if token:
                source = "environment:" + key
                break
    if token is None and userdata is not None:
        token = source_token("colab_secret:HF_TOKEN", lambda: userdata.get("HF_TOKEN"))
        if token:
            source = "colab_secret:HF_TOKEN"
    if token is None:
        token = source_token("huggingface_cached_token", cache_reader)
        if token:
            source = "huggingface_cached_token"

    def ask():
        if _prompt is not None:
            return _prompt(owner)
        if output is not None:
            return masked_colab_token(output, owner, access_mode=access_mode)
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            return getpass.getpass("Hugging Face " + access_mode + " token for " + owner + " (hidden): ")

    last_reason = "No verified Hugging Face credential is available."
    for attempt in range(1, max_attempts + 1):
        if token is None:
            environment.pop("HF_TOKEN", None)
            environment.pop("HUGGING_FACE_HUB_TOKEN", None)
            source = "masked_colab_form" if output is not None else "masked_terminal_prompt"
            print("[Hub authentication] Awaiting a " + access_mode + " token; source access is not verified yet.", flush=True)
            try:
                token = normalize_token(ask())
                secrets.append(token)
            except (Exception, KeyboardInterrupt) as exc:
                last_reason = safe_error(exc, secrets) or "Credential entry was interrupted."
                item = {"attempt": attempt, "source": source, "status": "input_failed", "error_type": type(exc).__name__, "error": last_reason}
                evidence["attempts"].append(item)
                record({"label": "huggingface_authentication", **item})
                print("[Hub authentication] " + last_reason, flush=True)
                if isinstance(exc, KeyboardInterrupt) or "cancelled" in last_reason.lower():
                    break
                continue
        environment["HF_TOKEN"] = token
        environment.pop("HUGGING_FACE_HUB_TOKEN", None)
        try:
            binding = preflight(config, directory, interactive=False)
            if not isinstance(binding, dict) or binding.get("verified") is not True:
                raise RuntimeError("Hugging Face preflight did not return a verified " + access_mode + " access receipt.")
            item = {"attempt": attempt, "source": source, "status": "verified"}
            evidence["attempts"].append(item)
            evidence["status"] = "verified"
            record({"label": "huggingface_authentication", **item})
            return binding
        except Exception as exc:
            last_reason = safe_error(exc, secrets)
            item = {"attempt": attempt, "source": source, "status": "preflight_failed", "error_type": type(exc).__name__, "error": last_reason,
                    "credential_retry_allowed": credential_error(exc)}
            evidence["attempts"].append(item)
            environment.pop("HF_TOKEN", None)
            environment.pop("HUGGING_FACE_HUB_TOKEN", None)
            token = None
            record({"label": "huggingface_authentication", **item})
            print("[Hub authentication] " + last_reason, flush=True)
            if not item["credential_retry_allowed"]:
                break
            if attempt < max_attempts:
                detail = ('read the existing private source evidence' if access_mode == 'read' else 'publish this private model repository')
                print("[Hub authentication] That credential cannot " + detail + ". Enter a token with " + access_mode + " access for " + owner + ".", flush=True)
    environment.pop("HF_TOKEN", None)
    environment.pop("HUGGING_FACE_HUB_TOKEN", None)
    evidence["status"] = "blocked"
    record({"label": "huggingface_authentication", "status": "blocked", "error": last_reason})
    raise AuthenticationBlocked("BLOCKED BEFORE TRAINING: " + last_reason, evidence) from None
