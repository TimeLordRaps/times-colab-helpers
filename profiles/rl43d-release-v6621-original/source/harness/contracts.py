"""Original prompt/serialization plus versioned final-answer HTML extraction.

Consumer harness imports only standard-library modules until model generation.
No source dataset, private Drive, training worker or grading code is required.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
from html.parser import HTMLParser
from collections.abc import Mapping

THREE_SHA256 = "76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495"
THREE_SIZE = 1272972


GENERATION_CONTRACT_VERSION = "rl43d-v5.0"
HTML_EXTRACTION_VERSION = "rl43d-final-answer-extraction.v2"

THREE_MODULE_URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"

SCENE_SYSTEM_PROMPT = (
    "You are an expert developer of interactive Three.js scenes. Fulfill the scene "
    "description, its objects, spatial relationships, materials, and requested interactions. "
    "Return one complete standalone HTML document in a single fenced html code block. "
    "Use Three.js as an ES module from " + THREE_MODULE_URL + ". "
    "Use only the Three.js core module. Do not import addons, examples/js or examples/jsm modules, or other libraries. "
    "Implement camera controls and requested interactions directly in the document. "
    "Do not claim that a scene has rendered or passed tests unless execution feedback establishes it."
)

def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def build_scene_messages(task, *, history=None, feedback_turns=None, system_prompt=SCENE_SYSTEM_PROMPT):
    """Canonical prompt. Objects are provided by the task, never inferred here."""
    if history is not None and feedback_turns is not None:
        raise ValueError("Pass history or feedback_turns, not both.")
    if isinstance(task, str):
        prompt, objects = task, []
    elif isinstance(task, Mapping):
        prompt, objects = task.get("prompt_text", task.get("prompt", "")), task.get("expected_objects") or []
    else:
        raise TypeError("task must be a prompt string or task dictionary.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty task prompt is required.")
    if not isinstance(objects, (list, tuple)) or any(not isinstance(o, str) or not o.strip() for o in objects):
        raise ValueError("expected_objects must contain nonempty strings provided by the task.")
    content = prompt
    if objects:
        content += "\n\nRequired scene objects from the task specification:\n" + "\n".join("- " + item for item in objects)
    messages = [{"role": "system", "content": str(system_prompt)}, {"role": "user", "content": content}]
    for turn in history if history is not None else feedback_turns or []:
        if turn.get("role") not in ("assistant", "user") or not isinstance(turn.get("content"), str):
            raise ValueError("Repair history must contain actual text assistant/user turns.")
        messages.append({"role": turn["role"], "content": turn["content"]})
    if messages[-1]["role"] != "user":
        raise ValueError("Generation messages must end with a user task or feedback turn.")
    return messages

def encode_scene_prompt(tokenizer, messages, *, enable_thinking=False):
    """Serialize once, without added special tokens or silent truncation."""
    if not isinstance(enable_thinking, bool):
        raise TypeError("V2 requires enable_thinking to be explicit True or False.")
    options = dict(tokenize=False, enable_thinking=enable_thinking)
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **options)
    without = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **options)
    if not isinstance(text, str) or not isinstance(without, str):
        raise TypeError("apply_chat_template(tokenize=False) must return text.")
    if text.startswith(without):
        prefix = text[len(without):]
    else:
        marker = "<|im_start|>assistant\n"
        if marker not in text:
            raise ValueError("Cannot isolate the assistant prefix from the active template.")
        prefix = text.rsplit(marker, 1)[1]
    open_thinking = prefix.rfind("<think>") > prefix.rfind("</think>")
    if not enable_thinking and open_thinking:
        raise ValueError("The template ignored enable_thinking=False and opened reasoning.")
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids = ids.tolist() if hasattr(ids, "tolist") else ids
    if not isinstance(ids, list) or any(isinstance(token, (list, tuple)) for token in ids):
        raise TypeError("tokenizer.encode must produce one flat token-ID list.")
    ids = [int(token) for token in ids]
    return {
        "prompt_text": text, "prompt_ids": ids, "assistant_prefix": prefix,
        "inherited_thinking_open": open_thinking, "enable_thinking": enable_thinking,
        "prompt_ids_sha256": _hash(ids), "messages_sha256": _hash(messages),
        "chat_template_sha256": _hash(str(getattr(tokenizer, "chat_template", "unavailable"))),
    }

class _SceneDocumentParser(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self.text, self.offsets = text, [0]
        self.offsets.extend(match.end() for match in re.finditer("\n", text))
        self.starts, self.ends, self.doctypes = [], [], []
    def _offset(self):
        line, col = self.getpos()
        return self.offsets[line-1]+col
    def handle_decl(self, decl):
        if decl.lower().startswith("doctype html"): self.doctypes.append(self._offset())
    def handle_starttag(self, tag, attrs):
        if tag.lower() == "html": self.starts.append(self._offset())
    def handle_startendtag(self, tag, attrs):
        if tag.lower() == "html": self.starts.extend([self._offset(), self._offset()])
    def handle_endtag(self, tag):
        if tag.lower() == "html":
            start = self._offset()
            match = re.match(r"</html\s*>", self.text[start:], re.IGNORECASE)
            if match: self.ends.append(start+match.end())

def _extract_document(response):
    """Return exactly one supplied document or ''; preserve script string bytes."""
    if not isinstance(response, str): return ""
    parser = _SceneDocumentParser(response)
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
        close = response.find(">", begin)+1
        if close and not response[close:start].strip(): start = begin
    return response[start:end].strip()


_THINK_LIKE = re.compile(r"<\s*/?\s*think(?=[^A-Za-z0-9_:-]|$)", re.IGNORECASE)


def extract_complete_html(response, *, inherited_thinking_open=False):
    """Select the final answer before parsing one complete HTML envelope.

    The historical document parser is unchanged. A leading, properly closed
    thinking block may itself contain HTML examples. Malformed, nested, duplicate
    or orphan thinking boundaries reject the response. Literal control-tag bytes
    inside the final HTML/JavaScript remain opaque and are preserved exactly.
    An opening already supplied by the chat template must be declared explicitly.
    This is envelope extraction, not HTML conformance or execution validation.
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
    parser = _SceneDocumentParser(final_answer)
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


def validate_generation_budgets(max_new_tokens=None, max_seconds=None):
    """None means context/EOS bounded, without an extra arbitrary token/deadline cap."""
    if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError('max_new_tokens must be a positive integer or None for remaining context.')
    if max_seconds is not None and (isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float)) or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be a finite positive number or None for no generation deadline.')


def model_context_limit(tokenizer, config):
    """Read actual model/tokenizer limits, ignoring HF's unknown-length sentinel.

    The text model's max_position_embeddings is required: a fabricated fallback
    or a tokenizer-only hint must not silently authorize unsupported positions.
    For a multimodal model, vision encoder positions are not language context.
    """
    get = lambda value, key: value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)
    text_config = get(config, 'text_config')
    text_config = config if text_config is None else text_config
    maximum = get(text_config, 'max_position_embeddings')
    if type(maximum) is not int or not 1 <= maximum < 1_000_000_000:
        raise ValueError('The text model must declare a finite positive max_position_embeddings.')
    tokenizer_limit = getattr(tokenizer, 'model_max_length', None)
    if type(tokenizer_limit) is int and 1 <= tokenizer_limit < 1_000_000_000:
        maximum = min(maximum, tokenizer_limit)
    return maximum


def remaining_generation_budget(context_limit, prompt_tokens, requested=None):
    validate_generation_budgets(requested)
    if type(context_limit) is not int or type(prompt_tokens) is not int or not 0 < prompt_tokens < context_limit:
        raise ValueError('The complete prompt leaves no generation room; no prompt truncation was performed.')
    available = context_limit - prompt_tokens
    return available if requested is None else min(available, requested)
