"""Small explicit CLI; importing it performs no work."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="times-colab")
    parser.add_argument("--version", action="store_true")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("hardware", help="Explicitly inspect available hardware")
    check = sub.add_parser("fingerprint", help="Hash a local JSONL dataset")
    check.add_argument("path")
    manifest = sub.add_parser("verify-profile", help="Verify an explicitly supplied source profile")
    manifest.add_argument("path")
    args = parser.parse_args(argv)
    if args.version:
        from . import __version__

        print(__version__)
    elif args.command == "hardware":
        from .runtime import hardware_info

        print(json.dumps(hardware_info(), indent=2))
    elif args.command == "fingerprint":
        from .datasets import dataset_fingerprint, read_jsonl

        rows = read_jsonl(args.path)
        print(json.dumps({"rows": len(rows), "sha256": dataset_fingerprint(rows)}))
    elif args.command == "verify-profile":
        from .profiles import Profile

        profile = Profile.from_directory(args.path)
        print(json.dumps(profile.describe(), indent=2))
    else:
        parser.print_help()
    return 0
