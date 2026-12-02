"""Byte identity and materialization checks for actual packaged source profiles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from times_colab_helpers.exceptions import IntegrityError
from times_colab_helpers.profiles import Profile, available_profiles


class Profiles(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.profile = Profile.bundled("rl43d-v6621")

    def tearDown(self):
        self.temporary.cleanup()

    def copy_profile(self):
        result = self.root / "profile"
        shutil.copytree(self.profile.directory, result)
        return result

    def test_bundled_profile_verifies_all_real_sources_and_browser_bytes(self):
        self.assertIn("rl43d-v6621", available_profiles())
        inventory = self.profile.verify()
        self.assertEqual(set(inventory), set(self.profile.manifest["files"]))
        self.assertIn("harness/assets/three_0.160.0.module.js", inventory)
        self.assertIn("release_tools/rlvr_train.py", inventory)
        manifest = self.profile.source / "release_tools/extension_manifest.json"
        self.assertEqual(
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
            self.profile.manifest["extension_manifest_sha256"],
        )

    def test_materialization_keeps_unchanged_source_and_existing_runtime(self):
        target = self.profile.materialize(self.root / "work")
        source = target / "release_tools/rlvr_train.py"
        stat = source.stat()
        runtime = target / ".venv-release" / "bin"
        runtime.mkdir(parents=True)
        (runtime / "python").write_text("owned runtime fixture")
        output = target / "runs" / "previous" / "result.json"
        output.parent.mkdir(parents=True)
        output.write_text('{"retained": true}')
        self.assertEqual(self.profile.materialize(target), target)
        self.assertEqual(source.stat().st_mtime_ns, stat.st_mtime_ns)
        self.assertEqual(output.read_text(), '{"retained": true}')

    def test_changed_source_is_rejected_before_destination_creation(self):
        copied = self.copy_profile()
        (copied / "source/release_tools/rlvr_rewards.py").write_text("invalid replacement")
        target = self.root / "never-created"
        with self.assertRaises(IntegrityError):
            Profile.from_directory(copied).materialize(target)
        self.assertFalse(target.exists())

    def test_changed_destination_is_never_silently_overwritten(self):
        target = self.profile.materialize(self.root / "work")
        changed = target / "harness/contracts.py"
        changed.write_text("deliberate local change")
        with self.assertRaises(IntegrityError):
            self.profile.materialize(target)
        self.assertEqual(changed.read_text(), "deliberate local change")

    def test_undeclared_source_file_is_rejected(self):
        copied = self.copy_profile()
        (copied / "source/release_tools/__init__.py").write_text("raise RuntimeError('not declared')")
        with self.assertRaises(IntegrityError):
            Profile.from_directory(copied)

    def test_undeclared_destination_import_is_rejected(self):
        target = self.profile.materialize(self.root / "work")
        injected = target / "release_tools/__init__.py"
        injected.write_text("raise RuntimeError('not declared')")
        with self.assertRaises(IntegrityError):
            self.profile.materialize(target)
        self.assertTrue(injected.is_file())

    def test_installer_bytecode_cache_is_not_copied_as_profile_source(self):
        copied = self.copy_profile()
        cache = copied / "source/harness/__pycache__/contracts.cpython-312.pyc"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"pip-generated-cache-fixture")
        profile = Profile.from_directory(copied)
        target = profile.materialize(self.root / "work")
        self.assertFalse((target / "harness/__pycache__").exists())

    @unittest.skipIf(os.name == "nt", "POSIX symbolic-link integrity contract")
    def test_source_and_active_destination_symlinks_are_rejected(self):
        copied = self.copy_profile()
        original = copied / "source/harness/contracts.py"
        original.unlink()
        original.symlink_to(self.profile.source / "harness/contracts.py")
        with self.assertRaises((ValueError, IntegrityError)):
            Profile.from_directory(copied)
        target = self.profile.materialize(self.root / "work")
        injected = target / "release_tools/extra.py"
        injected.symlink_to(self.profile.source / "harness/contracts.py")
        with self.assertRaises((ValueError, IntegrityError)):
            self.profile.materialize(target)

    def test_malformed_schema_and_unknown_profile_fail_explicitly(self):
        with self.assertRaises(ValueError):
            Profile.bundled("not-installed")
        copied = self.copy_profile()
        manifest = copied / "profile.json"
        value = json.loads(manifest.read_text())
        value["schema"] = "unexpected"
        manifest.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            Profile.from_directory(copied)

    def test_base_import_and_all_public_symbols_need_no_optional_packages(self):
        # -S disables site-packages, including every optional ML/cloud package.
        code = """
import json,socket,subprocess,sys
def forbidden(*args,**kwargs): raise RuntimeError('Import attempted external work')
subprocess.Popen=forbidden
socket.create_connection=forbidden
import times_colab_helpers as helpers
for name in helpers.__all__: getattr(helpers,name)
from times_colab_helpers.profiles import Profile
assert Profile.bundled().verify()
for name in ('torch','transformers','numpy','google.colab','huggingface_hub','mcp','playwright'):
    assert name not in sys.modules, name
print(json.dumps({'version':helpers.__version__,'exports':len(helpers.__all__)}))
"""
        package_source = Path(__file__).resolve().parents[1] / "src"
        result = subprocess.run(
            [sys.executable, "-S", "-c", code],
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": str(package_source)},
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(json.loads(result.stdout)["exports"], 10)


if __name__ == "__main__":
    unittest.main()
