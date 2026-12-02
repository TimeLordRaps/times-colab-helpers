"""Readable, verified workflow profiles with isolated execution layouts.

A profile keeps project configuration and reproducibility contracts out of the
general helpers. Materialization copies ordinary source files; it never executes
notebook cells, changes the parent interpreter's import path, or downloads weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from .artifacts import _manifest_files, hash_file, materialize_tree, verify_manifest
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
    _external_bindings: Mapping[str, Path] = field(default_factory=dict, repr=False, compare=False)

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

    def _inventory(self) -> tuple[dict[str, dict[str, Any]], frozenset[str]]:
        records = _manifest_files(self.manifest["files"])
        names = self.manifest.get("external_files", [])
        if (
            not isinstance(names, list)
            or not all(isinstance(name, str) for name in names)
            or len(names) != len(set(names))
            or not set(names).issubset(records)
        ):
            raise IntegrityError("External profile inputs must be distinct declared inventory paths.")
        if set(self._external_bindings) - set(names):
            raise IntegrityError("An external binding is not an external profile input.")
        return records, frozenset(names)

    @staticmethod
    def _verify_file(path: Path, record: Mapping[str, Any], name: str) -> None:
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
            raise IntegrityError(f"Profile input has a symbolic-link path: {name}")
        if not path.is_file() or path.stat().st_size != record["size"] or hash_file(path) != record["sha256"]:
            raise IntegrityError(f"Profile input bytes differ or are missing: {name}")

    def with_external_files(self, bindings: Mapping[str, str | os.PathLike[str]]) -> Profile:
        """Bind private runtime inputs to their exact declared byte identities.

        This returns a new profile and verifies local bytes. It does not copy
        files, authenticate or download anything. Only paths explicitly listed
        in the profile's ``external_files`` inventory may be supplied.
        """
        if not isinstance(bindings, Mapping):
            raise TypeError("External profile bindings must be a mapping.")
        _, declared = self._inventory()
        if set(bindings) - declared:
            raise IntegrityError("External bindings include an undeclared profile input.")
        normalized = {
            **self._external_bindings,
            **{name: Path(path).expanduser().absolute() for name, path in bindings.items()},
        }
        result = replace(self, _external_bindings=normalized)
        result.verify()
        return result

    @property
    def missing_external_files(self) -> tuple[str, ...]:
        """Required private inputs not present locally or explicitly bound."""
        _, declared = self._inventory()
        return tuple(
            sorted(
                name
                for name in declared
                if name not in self._external_bindings and not (self.source / name).is_file()
            )
        )

    def verify(self) -> dict[str, Any]:
        """Verify available sources and explicitly bound external input bytes.

        Missing declared external inputs are reported by
        :attr:`missing_external_files`, rather than claimed as verified.
        Materialization requires the complete inventory.
        """
        records, external = self._inventory()
        local = {
            name: record
            for name, record in records.items()
            if name not in external or (self.source / name).exists() or (self.source / name).is_symlink()
        }
        # pip may compile package-data .py files during wheel installation.
        # These are never materialized into a runnable profile workspace.
        caches = tuple(
            path.relative_to(self.source).as_posix()
            for path in self.source.rglob("*.pyc")
            if "__pycache__" in path.relative_to(self.source).parts
        )
        verified = verify_manifest(self.source, local, exact=True, excluded=caches)
        for name, path in self._external_bindings.items():
            self._verify_file(path, records[name], name)
            verified[name] = records[name]
        return verified

    def materialize(self, destination: str | os.PathLike[str]) -> Path:
        """Copy verified source into a workspace, retaining identical existing files.

        Runtime environments and output folders in a previously prepared workspace
        are retained. A changed declared source is an error, never overwritten.
        """
        self.verify()
        records, external = self._inventory()
        target = Path(destination).expanduser().absolute()
        external_sources: dict[str, Path] = {}
        for name in external:
            supplied = self._external_bindings.get(name, self.source / name)
            if not supplied.is_file() and name not in self._external_bindings:
                supplied = target / name
            if not supplied.is_file():
                raise IntegrityError(
                    "Profile materialization requires external input "
                    f"{name!r}. Bind its verified local file with with_external_files()."
                )
            self._verify_file(supplied, records[name], name)
            external_sources[name] = supplied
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
                    name = path.relative_to(target).as_posix()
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
            # Check all declared existing files before installing any missing
            # ones; intentionally do not walk owned virtual environments here.
            for name, record in records.items():
                path = target / name
                if path.exists() or path.is_symlink():
                    self._verify_file(path, record, name)
        local = {name: record for name, record in records.items() if name not in external}
        materialize_tree(self.source, target, local)
        pending = {
            name: path for name, path in external_sources.items() if path.absolute() != (target / name)
        }
        if pending:
            # Keep caller filenames unrestricted. The short-lived staging
            # directory maps only declared input names to their verified bytes.
            with tempfile.TemporaryDirectory(prefix="times-profile-inputs-") as directory:
                staging = Path(directory)
                for name, path in pending.items():
                    staged = staging / name
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, staged)
                materialize_tree(staging, target, {name: records[name] for name in pending})
        for name, record in records.items():
            self._verify_file(target / name, record, name)
        return target

    def describe(self) -> dict[str, Any]:
        """Return a small display-friendly summary without executing the profile."""
        return {
            "name": self.name,
            "version": self.manifest.get("version"),
            "kind": self.manifest.get("kind"),
            "source_files": len(self.manifest["files"]),
            "source_bytes": sum(item["size"] for item in self.manifest["files"].values()),
            "external_source_files": len(self.manifest.get("external_files", [])),
            "missing_external_files": list(self.missing_external_files),
            "identity": self.identity,
            "model_repo_id": self.manifest.get("model_repo_id"),
        }


def available_profiles() -> tuple[str, ...]:
    """List installed profiles without loading a model or touching cloud storage."""
    return tuple(_BUNDLED)
