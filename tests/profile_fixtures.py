"""Explicit fixture profile for tests that do not possess owner configuration.

The real 51 packaged code/assets files are copied unchanged. A tiny synthetic
external input replaces only the fixture's outer byte-inventory entry; it is
not a native model manifest and must never be used as live experiment evidence.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from times_colab_helpers import Profile

EXTERNAL_NAME = "release_tools/native_source_manifest.json"


def fixture_profile(root: Path) -> tuple[Profile, Path]:
    original = Profile.bundled()
    directory = root / "fixture-profile"
    shutil.copytree(original.directory, directory)
    private = root / "fixture-owner-input.json"
    body = b'{"fixture_only":true,"not_a_native_model_manifest":true}\n'
    private.write_bytes(body)
    manifest_path = directory / "profile.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][EXTERNAL_NAME] = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    manifest["test_fixture_only"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    profile = Profile.from_directory(directory).with_external_files({EXTERNAL_NAME: private})
    return profile, private
