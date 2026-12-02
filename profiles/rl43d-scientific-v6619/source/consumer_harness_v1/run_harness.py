#!/usr/bin/env python3
"""Stable entry point; reuse the environment created by setup_harness.py."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def main() -> int:
    root = Path(__file__).resolve().parent
    environment = root / ".venv-harness"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if python.is_file() and Path(sys.prefix).resolve() != environment.resolve():
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(root / ".harness-browser-cache"))
    from harness.cli import main as harness_main
    return harness_main()


if __name__ == "__main__":
    raise SystemExit(main())
