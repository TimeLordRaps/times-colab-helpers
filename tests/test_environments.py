"""Actual offline venv bootstrap, package install, and partial-pip recovery."""

import binascii
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from times_colab_helpers.artifacts import hash_file
from times_colab_helpers.environments import Environment, EnvironmentSetupError, installation_environment
from times_colab_helpers.exceptions import CommandError, UnsafePathError


def make_wheel(destination, files, dist_info):
    """Write a conventional wheel, including its PEP 427 RECORD hashes."""
    record = io.StringIO(newline="")
    writer = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, body in sorted(files.items()):
            archive.writestr(name, body)
            # Wheel RECORD uses URL-safe digest notation; source stays ordinary
            # UTF-8 package files, never an encoded Python bootstrap literal.
            digest = (
                binascii.b2a_base64(hashlib.sha256(body).digest(), newline=False)
                .decode()
                .rstrip("=")
                .replace("+", "-")
                .replace("/", "_")
            )
            writer.writerow((name, "sha256=" + digest, len(body)))
        record_name = dist_info + "/RECORD"
        writer.writerow((record_name, "", ""))
        archive.writestr(record_name, record.getvalue())
    return destination


def local_pip_wheel(root):
    """Repack installed host pip bytes so integration tests need no network."""
    distribution = importlib.metadata.distribution("pip")
    info = f"pip-{distribution.version}.dist-info"
    files = {}
    for entry in distribution.files or ():
        name = entry.as_posix()
        if "__pycache__" in entry.parts or name.endswith((".pyc", ".pyo")):
            continue
        if not (name.startswith("pip/") or name.startswith(info + "/")):
            continue
        if entry.name in {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"}:
            continue
        path = distribution.locate_file(entry)
        if path.is_file():
            files[name] = path.read_bytes()
    if "pip/__main__.py" not in files or info + "/METADATA" not in files:
        raise RuntimeError("Host pip cannot supply the offline integration wheel")
    return make_wheel(root / f"pip-{distribution.version}-py3-none-any.whl", files, info)


def fixture_wheel(root):
    info = "tch_environment_fixture-0.0.1.dist-info"
    files = {
        "tch_environment_fixture/__init__.py": b"ANSWER = 42\n",
        info
        + "/METADATA": b"Metadata-Version: 2.1\nName: tch-environment-fixture\nVersion: 0.0.1\nRequires-Python: >=3.11\n\nOffline installation fixture.\n",
        info
        + "/WHEEL": b"Wheel-Version: 1.0\nGenerator: times-colab-helpers-tests\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    return make_wheel(root / "tch_environment_fixture-0.0.1-py3-none-any.whl", files, info)


class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wheel_directory = tempfile.TemporaryDirectory()
        cls.pip_wheel = local_pip_wheel(Path(cls.wheel_directory.name))
        cls.fixture_wheel = fixture_wheel(Path(cls.wheel_directory.name))

    @classmethod
    def tearDownClass(cls):
        cls.wheel_directory.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.events = []
        self.environment = Environment(self.root / "isolated", callback=self.events.append)

    def test_real_fresh_install_and_partial_pip_repair(self):
        import pip

        host_pip_hash = hash_file(pip.__file__)
        poisoned = self.root / "must-not-receive-packages"
        poison = {
            "PYTHONHOME": str(poisoned),
            "PYTHONPATH": str(poisoned),
            "PYTHONUSERBASE": str(poisoned),
            "PIP_TARGET": str(poisoned),
            "PIP_PREFIX": str(poisoned),
            "PIP_ROOT": str(poisoned),
            "PIP_USER": "1",
            "PIP_REQUIREMENT": str(poisoned / "requirements.txt"),
            "PIP_INDEX_URL": "https://invalid.invalid/simple",
        }
        with mock.patch.dict(os.environ, poison):
            returned = self.environment.create(pip_wheel=self.pip_wheel)
            self.assertIs(returned, self.environment)
            fresh = json.loads(json.dumps(self.environment.receipt))
            fresh_path = self.environment.receipt_path
            installed = self.environment.install([self.fixture_wheel])
            install_path = self.environment.receipt_path
            self.assertEqual(installed["after"]["packages"]["tch-environment-fixture"], "0.0.1")
            self.assertEqual(installed["dependency_check"], "passed")
            self.assertEqual(installed["after"]["prefix"], str(self.environment.path))
            self.assertEqual(installed["after"]["executable"], str(self.environment.python))
            purelib = Path(installed["after"]["paths"]["purelib"])
            (purelib / "pip" / "__main__.py").unlink()
            record = purelib / f"pip-{installed['after']['pip_version']}.dist-info" / "RECORD"
            record.unlink()
            self.environment.create(pip_wheel=self.pip_wheel)
            repaired = json.loads(json.dumps(self.environment.receipt))
            repair_path = self.environment.receipt_path
            checked = self.environment.check()
            check_path = self.environment.receipt_path
        self.assertFalse(fresh["ensurepip_used"])
        self.assertTrue(fresh["created"])
        self.assertEqual(fresh["bootstrap_attempts"], 1)
        self.assertFalse(repaired["created"])
        self.assertFalse(repaired["before"]["pip_ready"])
        self.assertEqual(repaired["bootstrap_attempts"], 1)
        self.assertTrue(repaired["after"]["pip_ready"])
        self.assertTrue(repaired["after"]["pip_record_present"])
        self.assertEqual(checked["environment"]["packages"]["tch-environment-fixture"], "0.0.1")
        self.assertEqual(checked["dependency_check"], "passed")
        self.assertFalse(poisoned.exists())
        self.assertEqual(hash_file(pip.__file__), host_pip_hash)
        self.assertIsNone(importlib.util.find_spec("tch_environment_fixture"))
        self.assertTrue(any(event.kind == "start" for event in self.events))
        self.assertTrue(any(event.kind == "end" for event in self.events))
        if destination := os.environ.get("TCH_ENVIRONMENT_EVIDENCE"):
            destination = Path(destination).absolute()
            destination.parent.mkdir(parents=True, exist_ok=True)
            evidence = {
                "schema": "times-colab-helpers.environment-integration-test.v1",
                "status": "passed",
                "actual_installation": True,
                "network_used": False,
                "seed_origin": "repacked installed host pip distribution",
                "seed_wheel_sha256": hash_file(self.pip_wheel),
                "fixture_wheel_sha256": hash_file(self.fixture_wheel),
                "fresh": fresh,
                "install": installed,
                "partial_repair": repaired,
                "check": checked,
                "host_pip_sha256_unchanged": host_pip_hash,
                "host_fixture_absent": True,
                "poisoned_installation_targets_untouched": True,
            }
            destination.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
            for label, receipt_path in (
                ("fresh", fresh_path),
                ("install", install_path),
                ("repair", repair_path),
                ("check", check_path),
            ):
                shutil.copytree(
                    receipt_path.parent, destination.parent / f"environment-{label}", dirs_exist_ok=True
                )

    def test_reuse_keeps_existing_environment_and_pip(self):
        self.environment.create(pip_wheel=self.pip_wheel)
        purelib = Path(self.environment.receipt["after"]["paths"]["purelib"])
        marker = purelib / "retained.txt"
        marker.write_text("existing environment content")
        self.environment.create(pip_wheel=self.pip_wheel)
        self.assertFalse(self.environment.receipt["created"])
        self.assertEqual(self.environment.receipt["bootstrap_attempts"], 0)
        self.assertEqual(marker.read_text(), "existing environment content")

    def test_pip_check_failure_is_recorded_and_propagated(self):
        self.environment.create(pip_wheel=self.pip_wheel)
        self.environment.install([self.fixture_wheel])
        purelib = Path(self.environment.receipt["after"]["paths"]["purelib"])
        metadata = purelib / "tch_environment_fixture-0.0.1.dist-info" / "METADATA"
        metadata.write_text(
            metadata.read_text().replace(
                "\n\n", "\nRequires-Dist: deliberately-missing-tch-package>=99\n\n", 1
            )
        )
        with self.assertRaises(CommandError):
            self.environment.check()
        self.assertEqual(self.environment.receipt["status"], "failed")
        self.assertEqual(json.loads(self.environment.receipt_path.read_text())["status"], "failed")
        failed_step = self.environment.receipt["steps"][-1]
        self.assertEqual(failed_step["name"], "dependency-check")
        self.assertEqual(failed_step["status"], "failed")
        self.assertNotEqual(failed_step["returncode"], 0)
        self.assertTrue(Path(failed_step["log_path"]).is_file())

    def test_no_creation_or_installation_during_construction(self):
        with mock.patch("times_colab_helpers.environments.run_command") as run:
            environment = Environment(self.root / "absent")
        run.assert_not_called()
        self.assertFalse(environment.path.exists())

    def test_inherited_targets_are_explicitly_removed_but_proxy_cert_remain(self):
        values = {
            "PIP_TARGET": "/bad",
            "PIP_PREFIX": "/bad",
            "PIP_USER": "1",
            "PYTHONHOME": "/bad",
            "PYTHONPATH": "/bad",
            "PIP_INDEX_URL": "https://old.invalid",
            "HTTPS_PROXY": "http://proxy.invalid",
            "PIP_CERT": "/certificate.pem",
            "SSL_CERT_FILE": "/certificate.pem",
        }
        cleaned = installation_environment(values)
        for name in ("PIP_TARGET", "PIP_PREFIX", "PIP_USER", "PYTHONHOME", "PYTHONPATH", "PIP_INDEX_URL"):
            self.assertIsNone(cleaned[name])
        for name in ("HTTPS_PROXY", "PIP_CERT", "SSL_CERT_FILE"):
            self.assertEqual(cleaned[name], values[name])
        self.assertEqual(cleaned["PIP_CONFIG_FILE"], os.devnull)

    def test_rejects_host_prefix_and_unowned_nonempty_destination(self):
        with self.assertRaises(EnvironmentSetupError):
            Environment(sys.prefix).create(pip_wheel=self.pip_wheel)
        existing = self.root / "existing"
        existing.mkdir()
        (existing / "keep.txt").write_text("important")
        with self.assertRaises(EnvironmentSetupError):
            Environment(existing).create(pip_wheel=self.pip_wheel)
        self.assertEqual((existing / "keep.txt").read_text(), "important")
        self.assertFalse((existing / "pyvenv.cfg").exists())

    @unittest.skipIf(os.name == "nt", "Symlink creation needs a Windows privilege not assumed by this test")
    def test_rejects_symbolic_link_destination(self):
        real = self.root / "real"
        real.mkdir()
        link = self.root / "link"
        link.symlink_to(real, target_is_directory=True)
        with self.assertRaises(UnsafePathError):
            Environment(link).create(pip_wheel=self.pip_wheel)
        self.assertEqual(list(real.iterdir()), [])

    @unittest.skipIf(os.name == "nt", "This fake-interpreter boundary test uses a POSIX executable script")
    def test_rejects_interpreter_that_runs_in_base_prefix(self):
        target = self.environment.path
        (target / "bin").mkdir(parents=True)
        (target / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        # The executable is a launcher that bypasses venv discovery.
        script = target / "bin" / "python"
        script.write_text(f"#!/bin/sh\nexec '{sys.executable}' \"$@\"\n")
        script.chmod(0o700)
        with self.assertRaises(EnvironmentSetupError):
            self.environment.create(pip_wheel=self.pip_wheel)
        self.assertFalse(
            any(step["name"] == "bootstrap-local-pip" for step in self.environment.receipt["steps"])
        )

    def test_rejects_pip_options_and_nonfinite_timeouts_before_actions(self):
        with mock.patch("times_colab_helpers.environments.run_command") as run:
            for requirement in (["--target=/tmp"], "numpy==2.2.6", ["bad\nname"]):
                with self.subTest(requirement=requirement), self.assertRaises(ValueError):
                    self.environment.install(requirement)
            for timeout in (0, float("nan"), float("inf"), True):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    self.environment.create(timeout=timeout)
        run.assert_not_called()
        self.assertFalse(self.environment.path.exists())

    def test_failed_creation_receipt_is_saved(self):
        missing = Environment(
            self.root / "target", python=self.root / "does-not-exist", callback=self.events.append
        )
        with self.assertRaises(FileNotFoundError):
            missing.create(pip_wheel=self.pip_wheel)
        self.assertEqual(missing.receipt["status"], "failed")
        self.assertEqual(json.loads(missing.receipt_path.read_text())["error_type"], "FileNotFoundError")


if __name__ == "__main__":
    unittest.main()
