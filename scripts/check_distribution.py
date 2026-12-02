"""Inspect built wheel/sdist contents without importing or executing their code."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def inspect(path: Path, *, public: bool = False) -> dict[str, object]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            contents = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
        package = "times_colab_helpers/"
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            contents = {}
            for member in archive.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(f"Unexpected archive link: {member.name}")
                if member.isfile():
                    stream = archive.extractfile(member)
                    assert stream is not None
                    contents[member.name] = stream.read()
        roots = {PurePosixPath(name).parts[0] for name in contents}
        if len(roots) != 1:
            raise ValueError("Source distribution has an unexpected root layout.")
        package = next(iter(roots)) + "/src/times_colab_helpers/"
    else:
        raise ValueError(f"Not a wheel or sdist: {path}")
    for name in contents:
        parts = PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts:
            raise ValueError(f"Unsafe distribution path: {name}")
        if "profiles" in parts or "__pycache__" in parts or ".git" in parts:
            raise ValueError(f"Private profile or development state leaked: {name}")
        if name.endswith((".safetensors", ".gguf", ".pt", ".pth", ".log", ".pyc")):
            raise ValueError(f"Runtime/model artifact leaked: {name}")
    required = [
        "__init__.py",
        "cli.py",
        "workflow.py",
        "profiles.py",
        "scientific.py",
        "environments.py",
        "storage.py",
        "runtime.py",
        "html.py",
        "mcp.py",
        "rlvr.py",
        "py.typed",
    ]
    for name in required:
        if package + name not in contents:
            raise ValueError(f"Required package file absent: {name}")
    profile = package + "_profiles/rl43d_v6621/"
    manifest = json.loads(contents[profile + "profile.json"])
    external_files = set(manifest.get("external_files", []))
    if external_files != {"release_tools/native_source_manifest.json"}:
        raise ValueError("Unexpected owner-configuration boundary in the bundled profile.")
    verified_files = 0
    for name, record in manifest["files"].items():
        data = contents.get(profile + "source/" + name)
        if name in external_files:
            if data is not None:
                raise ValueError(f"Owner configuration leaked into the distribution: {name}")
            continue
        if (
            data is None
            or len(data) != record["size"]
            or hashlib.sha256(data).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Packaged backend inventory differs: {name}")
        verified_files += 1
    # The known personal destination was intentionally removed from the portable
    # backend. Exact historical originals remain only in the private Git repo.
    for name, data in contents.items():
        if re.search(rb"[A-Za-z0-9._%+-]+@(?:gmail|hotmail)\.com", data):
            raise ValueError(f"Personal account/destination data leaked into distribution: {name}")
    mirror = contents[profile + "source/release_tools/benchmark_mirror.py"]
    if re.search(rb"CAMPAIGN_FOLDER_ID\s*=\s*['\"][A-Za-z0-9_-]+['\"]", mirror):
        raise ValueError("Original Drive destination must be supplied at runtime.")
    private_destinations = [
        name
        for name, data in contents.items()
        if re.search(rb'"(?:folder_id|file_id)"\s*:\s*"[A-Za-z0-9_-]{20,}"', data)
    ]
    if public and private_destinations:
        raise ValueError(
            "Public publication blocked: move private Drive identifiers into an owner-supplied "
            "runtime profile first. Affected files: " + ", ".join(private_destinations)
        )
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "members": len(contents),
        "profile_files_verified": verified_files,
        "external_configuration_files": sorted(external_files),
        "private_profiles_excluded": True,
        "model_weights_included": False,
        "public_configuration_ready": not private_destinations,
        "private_destination_files": private_destinations,
    }


if __name__ == "__main__":
    public = "--public" in sys.argv[1:]
    paths = [value for value in sys.argv[1:] if value != "--public"]
    if not paths:
        raise SystemExit("Usage: python scripts/check_distribution.py [--public] dist/*.whl dist/*.tar.gz")
    print(json.dumps([inspect(Path(value), public=public) for value in paths], indent=2))
