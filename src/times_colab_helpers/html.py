"""Complete-document extraction and explicit generation-budget helpers.

The extraction contract is preserved from the MIT-licensed RL43D consumer
harness (final-answer-extraction.v2). It separates a correctly terminated think
block before identifying exactly one HTML envelope. This is not an HTML
conformance checker, browser execution result, or semantic quality judgment.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from html.parser import HTMLParser
from typing import Any

HTML_EXTRACTION_VERSION = "rl43d-final-answer-extraction.v2"
_THINK_LIKE = re.compile(r"<\s*/?\s*think(?=[^A-Za-z0-9_:-]|$)", re.IGNORECASE)


class _DocumentParser(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=False)
        self.text = text
        self.offsets = [0, *(match.end() for match in re.finditer("\n", text))]
        self.starts: list[int] = []
        self.ends: list[int] = []
        self.doctypes: list[int] = []

    def _offset(self) -> int:
        line, column = self.getpos()
        return self.offsets[line - 1] + column

    def handle_decl(self, decl: str) -> None:
        if decl.lower().startswith("doctype html"):
            self.doctypes.append(self._offset())

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "html":
            self.starts.append(self._offset())

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "html":
            # A self-closing root cannot represent a complete HTML document.
            self.starts.extend([self._offset(), self._offset()])

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "html":
            start = self._offset()
            match = re.match(r"</html\s*>", self.text[start:], re.IGNORECASE)
            if match:
                self.ends.append(start + match.end())


def _extract_document(response: str) -> str:
    """Return exactly one supplied document; preserve script-string bytes."""
    parser = _DocumentParser(response)
    try:
        parser.feed(response)
        parser.close()
    except Exception:
        return ""
    if len(parser.starts) != 1 or len(parser.ends) != 1 or parser.ends[0] <= parser.starts[0]:
        return ""
    start, end = parser.starts[0], parser.ends[0]
    preceding = [index for index in parser.doctypes if index < start]
    if preceding:
        begin = preceding[-1]
        close = response.find(">", begin) + 1
        if close and not response[close:start].strip():
            start = begin
    return response[start:end].strip()


def extract_complete_html(response: str, *, inherited_thinking_open: bool = False) -> str:
    """Select the final answer, then extract exactly one complete HTML envelope.

    Returns ``''`` when extraction fails. A leading, properly closed thinking
    block may itself contain HTML examples. Malformed, nested, duplicate or
    orphan thinking boundaries reject the response. Literal control-tag bytes
    inside final HTML/JavaScript remain opaque and are preserved exactly.

    An opening supplied by the model's chat template must be declared with
    ``inherited_thinking_open=True``. Callers must separately establish EOS,
    conformance, render success and task quality when those are required.
    """
    if not isinstance(response, str) or type(inherited_thinking_open) is not bool:
        return ""
    first = len(response) - len(response.lstrip())
    leading_open = response.startswith("<think>", first)
    final_start = 0
    if inherited_thinking_open or leading_open:
        scan_start = 0 if inherited_thinking_open else first + len("<think>")
        marker = _THINK_LIKE.search(response, scan_start)
        if marker is None or not response.startswith("</think>", marker.start()):
            return ""
        final_start = marker.start() + len("</think>")
    final_answer = response[final_start:]
    html = _extract_document(final_answer)
    if not html:
        return ""
    parser = _DocumentParser(final_answer)
    try:
        parser.feed(final_answer)
        parser.close()
    except Exception:
        return ""
    if len(parser.ends) != 1:
        return ""
    end = parser.ends[0]
    start = end - len(html)
    if start < 0 or final_answer[start:end] != html:
        return ""
    if _THINK_LIKE.search(final_answer, 0, start) or _THINK_LIKE.search(final_answer, end):
        return ""
    return html


def validate_generation_budgets(
    max_new_tokens: int | None = None,
    max_seconds: float | None = None,
) -> None:
    """Validate optional limits; None leaves context/EOS as the generation bound."""
    if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError("max_new_tokens must be positive or None for remaining context.")
    if max_seconds is not None and (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be finite and positive, or None for no deadline.")


def model_context_limit(tokenizer: Any, config: Any) -> int:
    """Read declared text-model limits, ignoring unknown tokenizer sentinels.

    A finite ``max_position_embeddings`` is required. A tokenizer-only hint or
    vision encoder's position limit never silently substitutes for text context.
    """

    def get(value: Any, key: str) -> Any:
        return value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)

    text_config = get(config, "text_config")
    text_config = config if text_config is None else text_config
    maximum = get(text_config, "max_position_embeddings")
    if type(maximum) is not int or not 1 <= maximum < 1_000_000_000:
        raise ValueError("The text model must declare finite positive max_position_embeddings.")
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    if type(tokenizer_limit) is int and 1 <= tokenizer_limit < 1_000_000_000:
        maximum = min(maximum, tokenizer_limit)
    return maximum


def remaining_generation_budget(
    context_limit: int,
    prompt_tokens: int,
    requested: int | None = None,
) -> int:
    """Return remaining model capacity, optionally bounded by a caller's limit.

    The full prompt must fit with at least one output position; no input is
    silently truncated. There is no arbitrary 8,192/65,536-token ceiling.
    """
    validate_generation_budgets(requested)
    if (
        type(context_limit) is not int
        or type(prompt_tokens) is not int
        or not 0 < prompt_tokens < context_limit
    ):
        raise ValueError("The complete prompt leaves no generation room; it was not truncated.")
    available = context_limit - prompt_tokens
    return available if requested is None else min(available, requested)
