"""Byte-integrity and path-boundary tests for the public artifact helpers."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from times_colab_helpers.artifacts import (
    atomic_write_json,
    build_manifest,
    canonical_json,
    hash_file,
    materialize_tree,
    verify_manifest,
)
from times_colab_helpers.exceptions import IntegrityError, UnsafePathError


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "a.txt").write_text("Readable UTF-8: 時間\n", encoding="utf-8")
        (self.source / "nested").mkdir()
        (self.source / "nested" / "b.bin").write_bytes(bytes(range(256)) * 40)

    def test_stream_hash_and_materialize_exact_bytes(self):
        manifest = build_manifest(self.source)
        expected = hashlib.sha256((self.source / "a.txt").read_bytes()).hexdigest()
        self.assertEqual(hash_file(self.source / "a.txt", chunk_size=3), expected)
        target = materialize_tree(self.source, self.root / "target", manifest)
        self.assertEqual(verify_manifest(target, manifest), manifest["files"])
        self.assertEqual(materialize_tree(self.source, target, manifest), target)

    def test_source_tamper_precedes_destination_writes(self):
        manifest = build_manifest(self.source)
        (self.source / "a.txt").write_text("changed")
        with self.assertRaises(IntegrityError):
            materialize_tree(self.source, self.root / "target", manifest)
        self.assertFalse((self.root / "target").exists())

    def test_existing_destination_collision_precedes_any_copy(self):
        manifest = build_manifest(self.source)
        target = self.root / "target"
        (target / "nested").mkdir(parents=True)
        (target / "nested" / "b.bin").write_bytes(b"old evidence")
        with self.assertRaises(IntegrityError):
            materialize_tree(self.source, target, manifest)
        self.assertFalse((target / "a.txt").exists())
        self.assertEqual((target / "nested" / "b.bin").read_bytes(), b"old evidence")

    def test_unsafe_manifest_names_rejected(self):
        for name in ("../escape", "/absolute", "a/../b", "a//b", "./a", "C:/bad", "a\\b", "bad\x00name"):
            with self.subTest(name=name), self.assertRaises(UnsafePathError):
                verify_manifest(self.source, {name: {"size": 0, "sha256": "0" * 64}})

    def test_extra_files_rejected_in_exact_mode(self):
        manifest = build_manifest(self.source)
        (self.source / "extra.txt").write_text("extra")
        with self.assertRaises(IntegrityError):
            verify_manifest(self.source, manifest)
        verify_manifest(self.source, manifest, exact=False)

    def test_manifest_sidecar_exclusion_is_explicit(self):
        manifest = build_manifest(self.source)
        atomic_write_json(self.source / "manifest.json", manifest)
        verify_manifest(self.source, manifest, excluded=("manifest.json",))
        with self.assertRaises(IntegrityError):
            verify_manifest(self.source, manifest, excluded=("a.txt",))

    @unittest.skipIf(os.name == "nt", "Symlink creation needs a Windows privilege not assumed by this test")
    def test_symlinks_in_source_and_destination_are_rejected(self):
        manifest = build_manifest(self.source)
        target = self.root / "target"
        target.mkdir()
        (target / "nested").symlink_to(self.source / "nested", target_is_directory=True)
        with self.assertRaises(UnsafePathError):
            materialize_tree(self.source, target, manifest)
        (self.source / "link.txt").symlink_to(self.source / "a.txt")
        with self.assertRaises(UnsafePathError):
            build_manifest(self.source)

    def test_fuse_no_hardlink_fallback_remains_verified(self):
        manifest = build_manifest(self.source)
        with mock.patch("times_colab_helpers.artifacts.os.link", side_effect=OSError("unsupported")):
            target = materialize_tree(self.source, self.root / "target", manifest)
        verify_manifest(target, manifest)
        self.assertFalse(list(target.rglob("*.pending")))

    def test_atomic_json_error_keeps_previous_bytes(self):
        path = self.root / "state.json"
        atomic_write_json(path, {"step": 1})
        previous = path.read_bytes()
        with mock.patch("times_colab_helpers.artifacts.os.replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                atomic_write_json(path, {"step": 2})
        self.assertEqual(path.read_bytes(), previous)
        self.assertFalse(list(path.parent.glob("*.pending")))

    def test_json_is_deterministic_utf8_and_rejects_nonfinite_numbers(self):
        self.assertEqual(canonical_json({"z": "時", "a": 1}), b'{"a":1,"z":"\xe6\x99\x82"}\n')
        with self.assertRaises(ValueError):
            atomic_write_json(self.root / "bad.json", {"bad": float("nan")})
        self.assertFalse((self.root / "bad.json").exists())

    def test_manifest_file_directory_collision(self):
        record = {"size": 0, "sha256": hashlib.sha256(b"").hexdigest()}
        with self.assertRaises(IntegrityError):
            verify_manifest(self.source, {"a": record, "a/b": record})

    def test_bad_record_types_rejected(self):
        for record in (
            {"size": True, "sha256": "0" * 64},
            {"size": 0, "sha256": "not-a-hash"},
            {"size": -1, "sha256": "0" * 64},
        ):
            with self.subTest(record=record), self.assertRaises(IntegrityError):
                verify_manifest(self.source, {"a.txt": record})

    def test_bare_manifest_may_contain_a_file_named_files(self):
        path = self.source / "files"
        path.write_bytes(b"ordinary file")
        manifest = build_manifest(self.source)
        self.assertEqual(verify_manifest(self.source, manifest["files"]), manifest["files"])


if __name__ == "__main__":
    unittest.main()
