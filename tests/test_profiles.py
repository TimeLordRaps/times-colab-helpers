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
import venv
from pathlib import Path

from profile_fixtures import EXTERNAL_NAME, fixture_profile

from times_colab_helpers.exceptions import IntegrityError
from times_colab_helpers.profiles import Profile, available_profiles


class Profiles(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.profile, self.owner_input = fixture_profile(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def copy_profile(self):
        result = self.root / "profile"
        shutil.copytree(self.profile.directory, result)
        return result

    def test_bundled_profile_verifies_all_real_sources_and_browser_bytes(self):
        self.assertIn("rl43d-v6621", available_profiles())
        profile = Profile.bundled()
        inventory = profile.verify()
        self.assertEqual(set(inventory), set(profile.manifest["files"]) - {EXTERNAL_NAME})
        self.assertEqual(len(inventory), 51)
        self.assertEqual(profile.missing_external_files, (EXTERNAL_NAME,))
        self.assertIn("harness/assets/three_0.160.0.module.js", inventory)
        self.assertIn("release_tools/rlvr_train.py", inventory)
        manifest = profile.source / "release_tools/extension_manifest.json"
        self.assertEqual(
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
            profile.manifest["extension_manifest_sha256"],
        )

    def test_actual_owner_binding_recreates_exact_registered_backend_bytes(self):
        owner = Path(__file__).resolve().parents[1] / "profiles/rl43d-owner-v6621/native_source_manifest.json"
        if not owner.is_file():
            self.skipTest("Private owner configuration is intentionally absent from public distributions")
        profile = Profile.bundled().with_external_files({EXTERNAL_NAME: owner})
        self.assertEqual(profile.missing_external_files, ())
        self.assertEqual(len(profile.verify()), 52)
        target = profile.materialize(self.root / "actual-owner-work")
        for name, record in profile.manifest["files"].items():
            data = (target / name).read_bytes()
            self.assertEqual(len(data), record["size"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["sha256"])
        self.assertEqual(
            profile.manifest["original_experiment_id"],
            "78286207136faa08434f8adcdb169c8687f4f0fe3196b0204681553cd84f285f",
        )
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json,sys; from pathlib import Path; "
                "from release_tools.publish_extensions import _package,_harness_amendment; "
                "from release_tools.rlvr_train import experiment_identity; "
                "root=Path('.'); _package(root,lambda message:None); _harness_amendment(root); "
                "config=json.loads((root/'release_tools/rlvr_config.json').read_text()); "
                "print(experiment_identity(config,root)[0]); assert 'torch' not in sys.modules",
            ],
            cwd=target,
            env={**os.environ, "PYTHONPATH": str(target)},
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        self.assertEqual(probe.stdout.strip(), profile.manifest["original_experiment_id"])

    def test_missing_external_input_is_explicit_and_writes_nothing(self):
        profile = Profile.bundled()
        target = self.root / "never-created"
        with self.assertRaisesRegex(IntegrityError, "with_external_files"):
            profile.materialize(target)
        self.assertFalse(target.exists())

    def test_binding_is_inert_and_does_not_change_profile_identity(self):
        unbound = Profile.from_directory(self.profile.directory)
        bound = unbound.with_external_files({EXTERNAL_NAME: self.owner_input})
        self.assertEqual(bound.identity, unbound.identity)
        self.assertEqual(unbound.missing_external_files, (EXTERNAL_NAME,))
        self.assertEqual(bound.missing_external_files, ())
        self.assertFalse((unbound.source / EXTERNAL_NAME).exists())
        self.assertEqual(len(unbound.verify()), 51)
        self.assertEqual(len(bound.verify()), 52)

    def test_changed_external_input_is_rejected_before_materialization(self):
        self.owner_input.write_text("changed external bytes")
        target = self.root / "never-created"
        with self.assertRaises(IntegrityError):
            self.profile.materialize(target)
        self.assertFalse(target.exists())

    def test_undeclared_and_traversing_external_bindings_are_rejected(self):
        for name in ("../outside.json", "/absolute.json", "harness/contracts.py"):
            with self.subTest(name=name), self.assertRaises(IntegrityError):
                self.profile.with_external_files({name: self.owner_input})

    def test_undeclared_external_inventory_is_rejected(self):
        copied = self.copy_profile()
        path = copied / "profile.json"
        value = json.loads(path.read_text())
        value["external_files"] = ["../outside.json"]
        path.write_text(json.dumps(value))
        with self.assertRaises(IntegrityError):
            Profile.from_directory(copied)

    def test_verified_existing_external_input_supports_workspace_reuse(self):
        target = self.profile.materialize(self.root / "work")
        self.owner_input.unlink()
        unbound = Profile.from_directory(self.profile.directory)
        self.assertEqual(unbound.materialize(target), target)
        (target / EXTERNAL_NAME).write_text("changed owner configuration")
        with self.assertRaises(IntegrityError):
            unbound.materialize(target)

    @unittest.skipIf(os.name == "nt", "POSIX symbolic-link input contract")
    def test_external_symlink_and_symlink_parent_are_rejected(self):
        link = self.root / "linked.json"
        link.symlink_to(self.owner_input)
        with self.assertRaises(IntegrityError):
            self.profile.with_external_files({EXTERNAL_NAME: link})
        parent = self.root / "linked-folder"
        parent.symlink_to(self.owner_input.parent, target_is_directory=True)
        with self.assertRaises(IntegrityError):
            self.profile.with_external_files({EXTERNAL_NAME: parent / self.owner_input.name})

    @unittest.skipIf(os.name == "nt", "POSIX venv interpreter symlink regression")
    def test_real_virtual_environment_is_retained_on_profile_reuse(self):
        target = self.profile.materialize(self.root / "work")
        environment = target / ".venv-harness"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        interpreter = environment / "bin/python"
        self.assertTrue(interpreter.is_symlink())
        self.assertEqual(self.profile.materialize(target), target)
        self.assertTrue(interpreter.is_symlink())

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
        profile = Profile.from_directory(copied).with_external_files({EXTERNAL_NAME: self.owner_input})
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
