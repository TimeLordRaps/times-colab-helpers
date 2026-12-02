"""Explicit credential resolution for notebook workflows.

Secrets remain in memory/child environments and never enter profiles, command
arguments, receipts, or notebook source. Importing this module does not prompt.
"""

from __future__ import annotations

import os
from getpass import getpass


def huggingface_token(*, prompt: bool = False) -> str:
    """Read HF_TOKEN, the matching Colab secret, or an existing Hub login.

    ``prompt=True`` permits a final hidden-input prompt during an explicitly
    started workflow. The token is returned, never printed or globally installed.
    """
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except ImportError:
            token = None
    if not token and prompt:
        token = getpass("Hugging Face token for the private model repository: ")
    if not isinstance(token, str) or not token.strip():
        raise RuntimeError(
            "Set the HF_TOKEN Colab secret/environment variable or sign in to Hugging Face first."
        )
    return token.strip()
