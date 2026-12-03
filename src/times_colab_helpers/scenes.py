"""Optional HTML generation through any explicitly supplied model client."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .clients import ModelClient
from .html import extract_complete_html


@dataclass(frozen=True)
class SceneResult:
    html: str
    checks: Mapping[str, Any] = field(default_factory=dict)


class SceneAgent:
    """Generate one complete HTML document; model and renderer remain configurable.

    Envelope verification alone does not establish HTML conformance or a working
    render. Supply ``verify`` for browser/semantic checks. No output token cap or
    hidden thinking requirement is added by this wrapper.
    """

    def __init__(
        self,
        client: ModelClient,
        *,
        system_prompt: str = "Return one complete HTML document implementing the user's request.",
        verify: Callable[[str], Mapping[str, Any]] | None = None,
    ) -> None:
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be nonempty text")
        if verify is not None and not callable(verify):
            raise TypeError("verify must be callable")
        self.client = client
        self.system_prompt = system_prompt
        self.verify = verify

    def generate(self, description: str) -> SceneResult:
        if not isinstance(description, str) or not description.strip():
            raise ValueError("description must be nonempty text")
        response = self.client.complete(
            [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": description}]
        )
        html = extract_complete_html(response)
        if not html:
            raise ValueError("Model did not return exactly one complete HTML document")
        checks: dict[str, Any] = {"complete_document": True, "render_verified": False}
        if self.verify is not None:
            observed = self.verify(html)
            if not isinstance(observed, Mapping) or observed.get("passed") is not True:
                raise ValueError("Generated HTML failed the configured verifier")
            checks["verifier"] = dict(observed)
            checks["render_verified"] = observed.get("render_verified") is True
        return SceneResult(html, checks)

    run = generate
