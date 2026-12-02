"""Readable, verified workflow profiles with isolated execution layouts.

A profile keeps project configuration and reproducibility contracts out of the
general helpers. Materialization copies ordinary source files; it never executes
notebook cells, changes the parent interpreter's import path, or downloads weights.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

from .artifacts import materialize_tree, verify_manifest
from .exceptions import IntegrityError

_BUNDLED = {"rl43d-v6621": "rl43d_v6621"}


@dataclass(frozen=True)
class Profile:
    """A named source tree and its exact byte inventory.

    Use :meth:`bundled` for the included RL43D release profile, or
    :meth:`from_directory` for a trusted project profile you maintain yourself.
    A matching hash establishes consistency, not independent author trust.
    """

    directory: Path
    manifest: dict[str, Any]

    @classmethod
    def bundled(cls, name: str = "rl43d-v6621") -> Profile:
        if name not in _BUNDLED:
            raise ValueError(f"Unknown bundled profile {name!r}; available: {', '.join(_BUNDLED)}")
        return cls.from_directory(
            Path(str(files("times_colab_helpers").joinpath("_profiles", _BUNDLED[name])))
        )

    @classmethod
    def from_directory(cls, directory: str | os.PathLike[str]) -> Profile:
        root = Path(directory).expanduser().absolute()
        if root.is_symlink() or (root / "profile.json").is_symlink():
            raise ValueError("Profile and manifest must be ordinary local paths.")
        value = json.loads((root / "profile.json").read_text(encoding="utf-8"))
        if value.get("schema") != "times-colab-helpers.profile.v1":
            raise ValueError("Unsupported profile schema.")
        if value.get("source_subdirectory") != "source" or not value.get("files"):
            raise ValueError("Profile must declare its complete source inventory.")
        profile = cls(root, value)
        profile.verify()
        return profile

    @property
    def name(self) -> str:
        return str(self.manifest["name"])

    @property
    def source(self) -> Path:
        return self.directory / "source"

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(self.manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest()

    def verify(self) -> dict[str, Any]:
        """Verify every declared source, including browser assets and licenses."""
        # pip may compile package-data .py files during wheel installation.
        # These are never materialized into a runnable profile workspace.
        caches = tuple(
            str(path.relative_to(self.source))
            for path in self.source.rglob("*.pyc")
            if "__pycache__" in path.relative_to(self.source).parts
        )
        return verify_manifest(self.source, self.manifest["files"], exact=True, excluded=caches)

    def materialize(self, destination: str | os.PathLike[str]) -> Path:
        """Copy verified source into a workspace, retaining identical existing files.

        Runtime environments and output folders in a previously prepared workspace
        are retained. A changed declared source is an error, never overwritten.
        """
        self.verify()
        target = Path(destination).expanduser().absolute()
        allowed_runtime = {
            ".venv-release",
            ".venv-harness",
            ".venv-gguf-convert",
            ".extension-setup",
            ".harness-setup",
            ".harness-browser-cache",
            ".llama-tools",
            "runs",
            ".times-colab-logs",
        }
        if target.exists():
            pending = [target]
            while pending:
                directory = pending.pop()
                for path in directory.iterdir():
                    name = str(path.relative_to(target))
                    if path.is_symlink():
                        raise IntegrityError(f"Unexpected symlink in active profile tree: {name}")
                    if path.is_dir():
                        if (
                            directory == target and path.name in allowed_runtime
                        ) or path.name == "__pycache__":
                            continue
                        pending.append(path)
                    elif name not in self.manifest["files"]:
                        raise IntegrityError(f"Undeclared active profile file: {name}")
        materialize_tree(self.source, target, self.manifest["files"])
        return target

    def describe(self) -> dict[str, Any]:
        """Return a small display-friendly summary without executing the profile."""
        return {
            "name": self.name,
            "version": self.manifest.get("version"),
            "kind": self.manifest.get("kind"),
            "source_files": len(self.manifest["files"]),
            "source_bytes": sum(item["size"] for item in self.manifest["files"].values()),
            "identity": self.identity,
            "model_repo_id": self.manifest.get("model_repo_id"),
        }


def available_profiles() -> tuple[str, ...]:
    """List installed profiles without loading a model or touching cloud storage."""
    return tuple(_BUNDLED)
