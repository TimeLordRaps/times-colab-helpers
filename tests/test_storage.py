"""Actual filesystem checkpoint transactions, retention, and interruption tests."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from times_colab_helpers.artifacts import atomic_write_json
from times_colab_helpers.exceptions import CapacityError, IntegrityError, StorageError, UnsafePathError
from times_colab_helpers.storage import DriveCheckpointStore, storage_capacity


class CheckpointStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.update_source(0)
        self.store = DriveCheckpointStore(self.root / "drive", "experiment-01")

    def update_source(self, step):
        (self.source / "model.bin").write_bytes((f"model-{step}" * 1000).encode())
        (self.source / "optimizer.json").write_text(json.dumps({"step": step, "rng": [1, 2, 3]}))

    def commit(self, step, **kwargs):
        self.update_source(step)
        return self.store.commit_directory(
            self.source, step=step, callback=kwargs.pop("callback", lambda event: None), **kwargs
        )

    def test_commits_full_inventory_and_restores_exact_bytes(self):
        checkpoint = self.commit(1)
        self.assertEqual(self.store.latest(), checkpoint)
        self.assertEqual(checkpoint.step, 1)
        self.assertEqual(checkpoint.file_count, 2)
        self.assertEqual(
            (checkpoint.path / "model.bin").read_bytes(), (self.source / "model.bin").read_bytes()
        )
        manifest = json.loads((checkpoint.path / "checkpoint_manifest.json").read_text())
        self.assertEqual(manifest["verification"], "mounted_filesystem_sha256_readback")
        self.assertFalse(manifest["independent_drive_api_attestation"])
        reopened = DriveCheckpointStore(self.root / "drive", "experiment-01")
        self.assertEqual(reopened.latest(), checkpoint)

    def test_retention_after_commit_preserves_previous_and_other_files(self):
        one = self.commit(1)
        two = self.commit(2)
        foreign = self.store.root / "checkpoints" / "step-000000000000-abcdefabcdef"
        foreign.mkdir()
        (foreign / "unrelated.txt").write_text("Do not delete")
        other = DriveCheckpointStore(self.root / "drive", "unrelated-run")
        other.save_json("report.json", {"keep": True})
        observed = []

        def record(event):
            if event.stage == "committed":
                observed.append((one.path.exists(), two.path.exists(), self.store.latest().step))

        three = self.commit(3, callback=record)
        self.assertEqual(observed, [(True, True, 3)])
        self.assertFalse(one.path.exists())
        self.assertTrue(two.path.exists())
        self.assertEqual(self.store.latest(), three)
        self.assertEqual((foreign / "unrelated.txt").read_text(), "Do not delete")
        self.assertTrue((other.root / "report.json").exists())

    def test_interrupted_copy_preserves_latest_and_previous_complete(self):
        first = self.commit(1)
        original_pointer = (self.store.root / "latest.json").read_bytes()

        def interrupt(event):
            if event.stage == "copying":
                raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.commit(2, callback=interrupt, heartbeat_seconds=0.000001)
        self.assertEqual((self.store.root / "latest.json").read_bytes(), original_pointer)
        self.assertEqual(self.store.latest(), first)
        self.assertTrue(list((self.store.root / "checkpoints").glob(".pending-*")))
        self.assertFalse((self.store.root / ".checkpoint-write.lock").exists())
        # The interrupted transaction does not prevent the next normal save.
        second = self.commit(2)
        self.assertEqual(self.store.latest(), second)
        self.assertTrue(first.path.exists())

    def test_tampered_data_is_rejected_even_at_same_size(self):
        checkpoint = self.commit(1)
        data = checkpoint.path / "model.bin"
        raw = data.read_bytes()
        data.write_bytes(b"x" + raw[1:])
        with self.assertRaises(IntegrityError):
            self.store.latest()
        self.assertEqual(self.store.latest(verify_bytes=False).step, 1)

    def test_corrupted_old_checkpoint_is_preserved_by_retention(self):
        first = self.commit(1)
        self.commit(2)
        path = first.path / "model.bin"
        raw = path.read_bytes()
        path.write_bytes(b"!" + raw[1:])
        third = self.commit(3)
        self.assertTrue(first.path.exists())
        self.assertEqual(self.store.latest(), third)

    def test_mismatched_completion_marker_is_not_accepted(self):
        checkpoint = self.commit(1)
        atomic_write_json(
            checkpoint.path / ".complete.json",
            {"store_id": self.store._owner["store_id"], "manifest_sha256": "0" * 64},
        )
        with self.assertRaises(IntegrityError):
            self.store.latest()

    def test_never_claims_existing_unowned_data(self):
        directory = self.root / "drive" / "unowned"
        directory.mkdir()
        (directory / "precious.bin").write_bytes(b"preserve")
        with self.assertRaises(StorageError):
            DriveCheckpointStore(self.root / "drive", "unowned")
        self.assertEqual((directory / "precious.bin").read_bytes(), b"preserve")
        self.assertFalse((directory / ".store-owner.json").exists())

    def test_insufficient_filesystem_space_stops_before_copy(self):
        with mock.patch(
            "times_colab_helpers.storage.shutil.disk_usage",
            return_value=SimpleNamespace(total=100, used=99, free=1),
        ):
            capacity = self.store.capacity(100, safety_margin_bytes=10)
            self.assertEqual(capacity["shortfall_bytes"], 109)
            self.assertEqual(capacity["remote_account_quota"], "unknown")
            with self.assertRaises(CapacityError):
                self.commit(1)
        self.assertIsNone(self.store.latest())
        self.assertFalse((self.store.root / "checkpoints").exists())

    def test_unsafe_paths_and_reserved_metadata_rejected(self):
        for name in ("../elsewhere", "/absolute", "nested/run", "bad\\run", ".."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                DriveCheckpointStore(self.root / "drive", name)
        for name in ("../report.json", "checkpoints/a.json", "latest.json", ".store-owner.json"):
            with self.subTest(name=name), self.assertRaises(UnsafePathError):
                self.store.save_json(name, {"bad": True})
        for keep in (0, 1, True):
            with self.subTest(keep=keep), self.assertRaises(ValueError):
                DriveCheckpointStore(self.root / "drive", "invalid-retention", keep=keep)

    @unittest.skipIf(os.name == "nt", "Symlink creation needs a Windows privilege not assumed by this test")
    def test_symlink_cannot_redirect_reports_or_checkpoint_source(self):
        outside = self.root / "outside"
        outside.mkdir()
        (self.store.root / "reports").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(UnsafePathError):
            self.store.save_json("reports/evidence.json", {"value": 1})
        self.assertFalse((outside / "evidence.json").exists())
        (self.source / "linked.bin").symlink_to(self.source / "model.bin")
        with self.assertRaises(UnsafePathError):
            self.commit(1)

    def test_no_backwards_latest_step(self):
        checkpoint = self.commit(3)
        with self.assertRaises(StorageError):
            self.commit(2)
        self.assertEqual(self.store.latest(), checkpoint)

    def test_store_owner_tamper_is_rejected(self):
        owner = self.store.root / ".store-owner.json"
        changed = {**self.store._owner, "store_id": "f" * 32}
        atomic_write_json(owner, changed)
        with self.assertRaises(StorageError):
            self.store.save_json("report.json", {})

    def test_exclusive_writer_lock_never_deletes_active_owner(self):
        lock = self.store.root / ".checkpoint-write.lock"
        value = {**self.store._owner, "lock_id": "existing", "pid": os.getpid(), "host": socket.gethostname()}
        atomic_write_json(lock, value)
        with self.assertRaises(StorageError):
            self.commit(1)
        with self.assertRaises(StorageError):
            self.store.recover_abandoned_lock()
        self.assertEqual(json.loads(lock.read_text()), value)

    def test_recover_verified_dead_writer_only(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        lock = self.store.root / ".checkpoint-write.lock"
        atomic_write_json(lock, {**self.store._owner, "pid": child.pid, "host": socket.gethostname()})
        self.assertTrue(self.store.recover_abandoned_lock())
        self.assertFalse(lock.exists())
        self.assertFalse(self.store.recover_abandoned_lock())

    def test_windows_liveness_uses_query_only_handle_and_preserves_active_lock(self):
        lock = self.store.root / ".checkpoint-write.lock"
        atomic_write_json(lock, {**self.store._owner, "pid": os.getpid(), "host": socket.gethostname()})
        api = mock.Mock()
        api.OpenProcess.return_value = 123

        def active(handle, output):
            output._obj.value = 259
            return 1

        api.GetExitCodeProcess.side_effect = active
        with (
            mock.patch("times_colab_helpers.storage._IS_WINDOWS", True),
            mock.patch("ctypes.WinDLL", return_value=api, create=True),
            mock.patch(
                "times_colab_helpers.storage.os.kill",
                side_effect=AssertionError("Windows liveness must never send a signal"),
            ) as kill,
        ):
            with self.assertRaises(StorageError):
                self.store.recover_abandoned_lock()
            kill.assert_not_called()
        api.OpenProcess.assert_called_once_with(0x1000, False, os.getpid())
        api.CloseHandle.assert_called_once_with(123)
        self.assertTrue(lock.exists())

    def test_windows_absent_pid_recovers_owned_lock_without_signalling(self):
        lock = self.store.root / ".checkpoint-write.lock"
        atomic_write_json(lock, {**self.store._owner, "pid": 12345, "host": socket.gethostname()})
        api = mock.Mock()
        api.OpenProcess.return_value = 0
        with (
            mock.patch("times_colab_helpers.storage._IS_WINDOWS", True),
            mock.patch("ctypes.WinDLL", return_value=api, create=True),
            mock.patch("ctypes.get_last_error", return_value=87, create=True),
            mock.patch(
                "times_colab_helpers.storage.os.kill",
                side_effect=AssertionError("Windows liveness must never send a signal"),
            ) as kill,
        ):
            self.assertTrue(self.store.recover_abandoned_lock())
            kill.assert_not_called()
        api.GetExitCodeProcess.assert_not_called()
        self.assertFalse(lock.exists())

    def test_windows_exited_process_handle_recovers_lock_and_closes_handle(self):
        lock = self.store.root / ".checkpoint-write.lock"
        atomic_write_json(lock, {**self.store._owner, "pid": 12345, "host": socket.gethostname()})
        api = mock.Mock()
        api.OpenProcess.return_value = 456

        def exited(handle, output):
            output._obj.value = 0
            return 1

        api.GetExitCodeProcess.side_effect = exited
        with (
            mock.patch("times_colab_helpers.storage._IS_WINDOWS", True),
            mock.patch("ctypes.WinDLL", return_value=api, create=True),
            mock.patch(
                "times_colab_helpers.storage.os.kill",
                side_effect=AssertionError("Windows liveness must never send a signal"),
            ) as kill,
        ):
            self.assertTrue(self.store.recover_abandoned_lock())
            kill.assert_not_called()
        api.CloseHandle.assert_called_once_with(456)
        self.assertFalse(lock.exists())

    def test_windows_query_failure_preserves_lock(self):
        lock = self.store.root / ".checkpoint-write.lock"
        atomic_write_json(lock, {**self.store._owner, "pid": 12345, "host": socket.gethostname()})
        api = mock.Mock()
        api.OpenProcess.return_value = 0
        with (
            mock.patch("times_colab_helpers.storage._IS_WINDOWS", True),
            mock.patch("ctypes.WinDLL", return_value=api, create=True),
            mock.patch("ctypes.get_last_error", return_value=5, create=True),
            mock.patch(
                "times_colab_helpers.storage.os.kill",
                side_effect=AssertionError("Windows liveness must never send a signal"),
            ) as kill,
        ):
            with self.assertRaises(StorageError):
                self.store.recover_abandoned_lock()
            kill.assert_not_called()
        self.assertTrue(lock.exists())

    def test_foreign_host_lock_requires_investigation(self):
        lock = self.store.root / ".checkpoint-write.lock"
        atomic_write_json(lock, {**self.store._owner, "pid": 999999999, "host": "another-host"})
        with self.assertRaises(StorageError):
            self.store.recover_abandoned_lock()
        self.assertTrue(lock.exists())

    def test_empty_or_reserved_source_is_rejected(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(StorageError):
            self.store.commit_directory(empty, step=1, callback=lambda event: None)
        (self.source / "checkpoint_manifest.json").write_text("{}")
        with self.assertRaises(StorageError):
            self.commit(1)

    def test_account_quota_is_never_inferred_from_disk_free(self):
        result = storage_capacity(self.root, required_bytes=1)
        self.assertEqual(result["scope"], "mounted_filesystem")
        self.assertEqual(result["remote_account_quota"], "unknown")
        self.assertTrue(result["sufficient"])


if __name__ == "__main__":
    unittest.main()
