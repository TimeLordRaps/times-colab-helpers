"""Explicit, dependency-free model clients for caller-selected inference backends.

No network or credential access occurs at construction or import time. A client
revision is an operator assertion about the deployed model and its settings; it
must change when those settings or model bytes change.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .runtime import sanitize_text


def canonical_json(value: Any) -> str:
    """Serialize JSON data deterministically, rejecting non-finite numbers."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def identity_hash(value: Any) -> str:
    """Return a content identity without exposing the underlying configuration."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class ModelClientError(RuntimeError):
    """Inference failed or returned an incomplete or invalid response."""


@runtime_checkable
class ModelClient(Protocol):
    """Interface accepted by LMJudge; custom/local backends need only these members.

    Implementations used concurrently must be thread safe. Use one dataset
    worker for a local model that must be invoked serially.
    """

    @property
    def identity(self) -> str:
        """Stable identity covering model revision and inference configuration."""
        ...

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """Return complete final text or raise; do not silently return truncation."""
        ...


@dataclass(frozen=True)
class FunctionClient:
    """Wrap an explicitly provided local/provider callback with a version identity.

    The callback owns tokenization, batching, model loading, and any credential
    handling. Include all behavior-changing settings in ``revision`` or
    ``configuration``. Callback exceptions are not echoed into client errors.
    """

    function: Callable[[Sequence[Mapping[str, Any]]], str] = field(repr=False, compare=False)
    revision: str
    configuration: Mapping[str, Any] = field(default_factory=dict, repr=False)
    _identity: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not callable(self.function) or not isinstance(self.revision, str) or not self.revision.strip():
            raise ValueError("Provide a callable and an explicit nonempty model revision.")
        _reject_credentials(self.configuration)
        object.__setattr__(
            self,
            "_identity",
            identity_hash(
                {
                    "adapter": "function-v1",
                    "revision": self.revision,
                    "config": self.configuration,
                }
            ),
        )

    @property
    def identity(self) -> str:
        return self._identity

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str:
        try:
            result = self.function(messages)
        except Exception as exc:  # noqa: BLE001 - caller-owned backend boundary; never echo its values
            raise ModelClientError(f"Model callback failed ({type(exc).__name__}).") from None
        if not isinstance(result, str) or not result.strip():
            raise ModelClientError("Model callback returned no final text.")
        return result


def _reject_credentials(value: Any) -> None:
    """Keep credentials out of configuration dictionaries and cache identities."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("Configuration keys must be strings.")
            normalized = key.lower().replace("-", "_")
            if normalized in {
                "api_key",
                "password",
                "passwd",
                "secret",
                "authorization",
                "token",
                "access_token",
                "refresh_token",
                "auth_token",
                "credential",
                "credentials",
            } or normalized.endswith(("_api_key", "_password", "_secret")):
                raise ValueError("Supply credentials through a secret provider, never configuration.")
            _reject_credentials(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_credentials(child)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: Any, msg: Any, headers: Any, newurl: Any) -> None:
        # Never forward a bearer credential to a redirected host.
        return None


@dataclass(frozen=True)
class ChatClient:
    """Call an explicitly selected ``/chat/completions`` HTTP endpoint.

    ``endpoint`` is the complete URL, e.g. a local server's
    ``http://localhost:8080/v1/chat/completions``. It is never guessed. Set
    ``api_key_env`` to an environment variable name when authentication is
    needed. No generation limit is added unless supplied in ``generation``.
    ``response_format`` is opt-in because compatible servers differ.

    Only transport failures, HTTP 408/429 and 5xx are retried, with a finite
    attempt count. Endpoint redirects are rejected to protect credentials.
    """

    endpoint: str = field(repr=False)
    model: str = field(repr=False)
    revision: str
    api_key_env: str | None = field(default=None, repr=False)
    generation: Mapping[str, Any] = field(default_factory=dict, repr=False)
    response_format: Mapping[str, Any] | None = field(default=None, repr=False)
    timeout: float = 120.0
    max_attempts: int = 3
    retry_delay: float = 1.0
    max_response_bytes: int = 16 * 1024 * 1024
    _body_config: str = field(init=False, repr=False)
    _identity: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlsplit(self.endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Endpoint must be HTTP(S), without embedded credentials, query, or fragment.")
        for value in (self.model, self.revision):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Provide an explicit model and revision.")
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str) or not self.api_key_env.strip()
        ):
            raise ValueError("api_key_env must be an environment variable name or None.")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 20:
            raise ValueError("max_attempts must be an integer from 1 to 20.")
        for name, value in (
            ("timeout", self.timeout),
            ("retry_delay", self.retry_delay),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            if value < 0 or (name == "timeout" and value == 0):
                raise ValueError(f"{name} is outside its allowed range.")
        if type(self.max_response_bytes) is not int or self.max_response_bytes < 1:
            raise ValueError("max_response_bytes must be positive.")
        if set(self.generation) & {"model", "messages", "stream", "response_format"}:
            raise ValueError("Generation settings cannot override protocol fields.")
        _reject_credentials(self.generation)
        _reject_credentials(self.response_format)
        config = dict(self.generation)
        if self.response_format is not None:
            config["response_format"] = dict(self.response_format)
        # Freeze mutable caller dictionaries into a canonical snapshot.
        object.__setattr__(self, "_body_config", canonical_json(config))
        object.__setattr__(
            self,
            "_identity",
            identity_hash(
                {
                    "adapter": "chat-completions-v1",
                    "endpoint": self.endpoint,
                    "model": self.model,
                    "revision": self.revision,
                    "generation": config,
                }
            ),
        )

    @property
    def identity(self) -> str:
        return self._identity

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str:
        if not messages:
            raise ValueError("At least one message is required.")
        body = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            **json.loads(self._body_config),
        }
        data = canonical_json(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key_env is not None:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise ModelClientError("The configured API-key environment variable is empty.")
            if "\r" in key or "\n" in key:
                raise ModelClientError("The configured API key is invalid.")
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        opener = urllib.request.build_opener(_NoRedirect())
        for attempt in range(self.max_attempts):
            try:
                with opener.open(request, timeout=self.timeout) as response:
                    payload = response.read(self.max_response_bytes + 1)
                if len(payload) > self.max_response_bytes:
                    raise ModelClientError("Model response exceeds the explicit response-size limit.")
                return self._parse(payload)
            except urllib.error.HTTPError as exc:
                status = exc.code
                exc.close()
                retryable = status in {408, 429} or 500 <= status <= 599
                if not retryable or attempt + 1 == self.max_attempts:
                    raise ModelClientError(f"Model endpoint returned HTTP {status}.") from None
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt + 1 == self.max_attempts:
                    raise ModelClientError("Model transport failed after the configured attempts.") from None
            if self.retry_delay:
                time.sleep(min(30.0, self.retry_delay * (2**attempt)))
        raise ModelClientError("Model request did not complete.")

    @staticmethod
    def _parse(payload: bytes) -> str:
        try:
            result = json.loads(payload)
            choices = result["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("one choice required")
            choice = choices[0]
            if choice.get("finish_reason") != "stop":
                raise ModelClientError("Model output was truncated, refused, or did not finish normally.")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("text required")
            return content
        except ModelClientError:
            raise
        except (ValueError, TypeError, KeyError, IndexError):
            raise ModelClientError("Model endpoint returned an invalid chat-completion response.") from None


def safe_error(exc: Exception) -> str:
    """Short diagnostics without response bodies or unknown callback exceptions."""
    if isinstance(exc, ModelClientError):
        return sanitize_text(str(exc))[:500]
    return f"{type(exc).__name__}: judgment did not produce a valid result."
