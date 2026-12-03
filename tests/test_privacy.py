"""Release privacy checks using only visibly synthetic values and local files."""

import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "check_public", Path(__file__).resolve().parents[1] / "scripts" / "check_public.py"
)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


class PublicPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root / "public"
        self.project.mkdir()

    def test_safe_tree_and_no_reply_metadata(self):
        (self.project / "example.py").write_text("print('readable source')\n")
        (self.project / "NOTICE").write_text("12345+example@users.noreply.github.com\n")
        result = CHECK.scan([self.project])
        self.assertTrue(result["passed"])

    def test_detects_owner_destination_without_echoing_it(self):
        value = "1" + "SyntheticOwnerId" * 3
        (self.project / "settings.py").write_text(
            'url = "https://colab.research.google.com/drive/' + value + '"'
        )
        result = CHECK.scan([self.project])
        self.assertFalse(result["passed"])
        self.assertNotIn(value, json.dumps(result))
        self.assertIn("drive_or_colab_destination", result["counts"])

    def test_exact_test_only_synthetic_exception(self):
        value = "hf_" + "0" * 32
        tests = self.project / "tests"
        tests.mkdir()
        (tests / "test_fixture.py").write_text(repr(value))
        allowed = CHECK.scan([self.project])
        self.assertTrue(allowed["passed"])
        self.assertEqual(allowed["synthetic_test_exceptions"], 1)
        (self.project / "config.py").write_text(repr(value))
        self.assertFalse(CHECK.scan([self.project])["passed"])

    def test_private_fingerprint_never_uses_fixture_exception(self):
        value = "hf_" + "0" * 32
        tests = self.project / "tests"
        tests.mkdir()
        (tests / "test_fixture.py").write_text(repr(value))
        denylist = self.root / "private.json"
        denylist.write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "category": "synthetic_private_value",
                            "sha256": hashlib.sha256(value.encode()).hexdigest(),
                        }
                    ]
                }
            )
        )
        result = CHECK.scan([self.project], denylist)
        self.assertFalse(result["passed"])
        self.assertNotIn(value, json.dumps(result))

    def test_private_denylist_cannot_live_in_public_tree(self):
        denylist = self.project / "denylist.json"
        denylist.write_text('{"entries": []}')
        with self.assertRaises(ValueError):
            CHECK.scan([self.project], denylist)

    def test_private_repository_fingerprint_inside_url(self):
        value = "synthetic-owner/private-model"
        (self.project / "example.md").write_text("https://huggingface.co/" + value)
        denylist = self.root / "private.json"
        denylist.write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "category": "synthetic_repository",
                            "sha256": hashlib.sha256(value.encode()).hexdigest(),
                        }
                    ]
                }
            )
        )
        result = CHECK.scan([self.project], denylist)
        self.assertFalse(result["passed"])
        self.assertIn("known_private_value:synthetic_repository", result["counts"])
        self.assertNotIn(value, json.dumps(result))

    def test_wheel_and_sdist_member_contents_are_inspected(self):
        payload = b'{"cells": [{"outputs": [{"text": "synthetic saved result"}]}]}'
        wheel = self.root / "package.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("package/example.ipynb", payload)
        sdist = self.root / "package.tar.gz"
        with tarfile.open(sdist, "w:gz") as archive:
            entry = tarfile.TarInfo("package/example.ipynb")
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
        result = CHECK.scan([wheel, sdist])
        self.assertEqual(result["counts"]["saved_notebook_outputs"], 2)

    def test_archive_escape_and_binary_are_rejected(self):
        wheel = self.root / "package.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("../escape.py", "print('no extraction')")
            archive.writestr("package/opaque.dat", b"\xff\x00\xff")
        result = CHECK.scan([wheel])
        self.assertIn("unsafe_archive_member", result["counts"])
        self.assertIn("uninspected_binary", result["counts"])
        self.assertFalse((self.root / "escape.py").exists())

    def test_secret_filename_is_detected_and_redacted(self):
        value = "hf_" + "0" * 32
        (self.project / (value + ".txt")).write_text("otherwise harmless source")
        result = CHECK.scan([self.project])
        self.assertFalse(result["passed"])
        self.assertIn("filename:huggingface_token", result["counts"])
        self.assertNotIn(value, json.dumps(result))
        self.assertIn("[redacted]", result["findings"][0]["path"])

    def test_git_history_finds_removed_private_profile(self):
        for args in (
            ["git", "init", "-q", str(self.project)],
            [
                "git",
                "-C",
                str(self.project),
                "config",
                "user.name",
                "Synthetic Example",
            ],
            [
                "git",
                "-C",
                str(self.project),
                "config",
                "user.email",
                "example@users.noreply.github.com",
            ],
        ):
            subprocess.run(args, check=True, capture_output=True)
        profile = self.project / "profiles"
        profile.mkdir()
        file = profile / "private.json"
        file.write_text("{}")
        subprocess.run(["git", "add", "."], cwd=self.project, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-qm", "synthetic fixture"],
            cwd=self.project,
            check=True,
            capture_output=True,
        )
        file.unlink()
        subprocess.run(["git", "add", "-u"], cwd=self.project, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-qm", "remove synthetic fixture"],
            cwd=self.project,
            check=True,
            capture_output=True,
        )
        self.assertTrue(CHECK.scan([self.project])["passed"])
        result = CHECK.scan([self.project], git_history=True)
        self.assertFalse(result["passed"])
        self.assertIn("private_profile_or_configuration_path", result["counts"])
        self.assertEqual(result["git_history_checked"][0]["commits"], 2)


if __name__ == "__main__":
    unittest.main()
