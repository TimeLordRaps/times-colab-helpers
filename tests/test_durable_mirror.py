"""Run only with synthetic checkpoints and local temporary directories."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_full_stage as baseline

from times_colab_helpers import durable_mirror as dm
from times_colab_helpers import full_stage_identity

ToyAdam = baseline.ToyAdam


def create_remote(p):
    r = p / "mirror"
    r.mkdir()
    return dm.DurableCheckpointMirror(r)


@unittest.skipUnless(os.name == "posix" and hasattr(os, "O_NOFOLLOW"), "requires POSIX journal")
class MirrorTests(unittest.TestCase):
    def case(self, tmp, crash=5):
        p = Path(tmp)
        remote = create_remote(p)
        tickets = []
        local = p / "local"
        with self.assertRaises(KeyboardInterrupt):
            ToyAdam(crash=crash).run(local, mirror=remote, announce=tickets.append)
        return p, remote, local, tickets

    def restore(self, p, remote, ticket, **kw):
        return remote.restore(
            ticket,
            p,
            expected_identity=kw.get("identity", ticket.identity),
            minimum_step=kw.get("floor", ticket.step),
            minimum_attempt=kw.get("attempt", ticket.attempt),
        )

    def test_real_process_death_restore_into_new_vm_tree_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            expected = ToyAdam()
            expected.run(p / "uninterrupted")
            process = subprocess.run(
                [sys.executable, "-B", __file__, "--abrupt", str(p)], capture_output=True, text=True
            )
            self.assertEqual(process.returncode, 17, process.stderr)
            tickets = [dm.MirrorTicket(**json.loads(s)) for s in process.stdout.splitlines()]
            self.assertEqual([t.step for t in tickets], [0, 3])
            t = tickets[-1]
            expected_identity = full_stage_identity(baseline.CFG, baseline.IDENTITY, mirrored=True)
            self.assertEqual(t.identity, expected_identity)
            new_root = p / "newvm"
            new_root.mkdir()
            m = dm.DurableCheckpointMirror(p / "mirror")
            ack = self.restore(new_root / "restored", m, t)
            self.assertEqual(ack["step"], 3)
            resumed = ToyAdam()
            result = resumed.run(new_root / "restored", resume=True, mirror=m, announce=lambda _: None)
            self.assertEqual(result["attempt"], 2)
            self.assertEqual(resumed.snapshot(), expected.snapshot())
            self.assertEqual(
                (new_root / "restored/step-000000010/state.bin").read_bytes(),
                (p / "uninterrupted/step-000000010/state.bin").read_bytes(),
            )

    def test_copy_interruption_preserves_previous_sealed_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, local, t = self.case(tmp)
            prior = t[-1]
            folder = m.root / prior.generation
            before = {n.name: n.read_bytes() for n in folder.iterdir()}
            old = dm._copy_new

            def broken(src, dest, entry):
                if dest.name == "state.bin":
                    dest.write_bytes(b"partial")
                    raise OSError("interrupted mirror upload")
                old(src, dest, entry)

            with patch.object(dm, "_copy_new", side_effect=broken):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    m.publish(local, 3, prior.identity)
            new = [x for x in m.root.iterdir() if x.name not in {"attempts", *(x.generation for x in t)}]
            self.assertEqual(len(new), 1)
            self.assertFalse((new[0] / dm.SEAL).exists())
            self.assertEqual(before, {n.name: n.read_bytes() for n in folder.iterdir()})
            self.assertEqual(self.restore(p / "restored", m, prior)["step"], 3)

    def test_partial_seal_cannot_be_selected_even_with_intended_ticket(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, local, t = self.case(tmp)
            old = dm._write_new
            claimed = []

            def broken(dest, raw):
                if dest.name == dm.SEAL:
                    d = json.loads(raw)
                    claimed.append(
                        dm.MirrorTicket(
                            d["generation"],
                            d["identity"],
                            d["step"],
                            d["attempt"],
                            hashlib.sha256(raw).hexdigest(),
                        )
                    )
                    old(dest, raw[:15])
                    raise OSError("seal interrupted")
                return old(dest, raw)

            with patch.object(dm, "_write_new", side_effect=broken):
                with self.assertRaisesRegex(OSError, "seal interrupted"):
                    m.publish(local, 3, t[-1].identity)
            with self.assertRaisesRegex(ValueError, "seal hash"):
                self.restore(p / "bad", m, claimed[0])
            self.assertFalse((p / "bad").exists())
            self.assertEqual(self.restore(p / "good", m, t[-1])["step"], 3)

    def test_publish_does_not_rename_on_remote_and_seal_written_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, m, local, t = self.case(tmp)
            old = dm._write_new
            seen = []

            def inspect(dest, raw):
                seen.append({p.name for p in dest.parent.iterdir()})
                return old(dest, raw)

            with (
                patch.object(dm, "_write_new", side_effect=inspect),
                patch.object(dm.os, "rename", side_effect=AssertionError("remote rename forbidden")),
                patch.object(dm.os, "replace", side_effect=AssertionError("remote replace forbidden")),
            ):
                ticket = m.publish(local, 3, t[-1].identity)
            self.assertEqual(seen, [set(dm.FILES)])
            self.assertTrue((m.root / ticket.generation / dm.SEAL).is_file())

    def test_corrupt_payload_no_restore_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, t = self.case(tmp)
            s = m.root / t[-1].generation / "state.bin"
            b = s.read_bytes()
            s.write_bytes(bytes([b[0] ^ 1]) + b[1:])
            with self.assertRaisesRegex(ValueError, "copied bytes"):
                self.restore(p / "bad", m, t[-1])
            self.assertFalse((p / "bad").exists())

    def test_mixed_generation_inventory_and_identity_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, t = self.case(tmp)
            newest = m.root / t[-1].generation
            oldest = m.root / t[0].generation
            (newest / "receipt.json").write_bytes((oldest / "receipt.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "copied bytes"):
                self.restore(p / "mixed", m, t[-1])
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.restore(p / "alien", m, t[-1], identity="a" * 64)
            extra = m.root / t[0].generation / "unexpected.txt"
            extra.write_text("foreign file")
            with self.assertRaisesRegex(ValueError, "inventory"):
                self.restore(p / "extra", m, t[0])

    def test_stale_ticket_and_ledger_floor_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, t = self.case(tmp)
            with self.assertRaisesRegex(ValueError, "checkpoint floor"):
                self.restore(p / "stale", m, t[0], floor=3)
            with self.assertRaisesRegex(ValueError, "attempt ledger"):
                self.restore(p / "stale", m, t[-1], attempt=2)
            self.assertFalse((p / "stale").exists())

    def test_later_reserved_attempt_survives_restore_of_older_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, t = self.case(tmp)
            ticket = t[-1]
            m.reserve_attempt(ticket.identity, 2)
            ack = self.restore(p / "restored", m, ticket, attempt=2)
            self.assertEqual(ack["attempts_accounted"], 2)
            r = ToyAdam().run(p / "restored", resume=True, mirror=m, announce=lambda _: None)
            self.assertEqual(r["attempt"], 3)

    def test_partial_reservation_and_wrong_writer_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, t = self.case(tmp)
            with self.assertRaisesRegex(ValueError, "mixed"):
                m.reserve_attempt("e" * 64, 2)
            path = m.root / "attempts/attempt-002.json"
            path.write_bytes(b'{"identity":')
            with self.assertRaises(ValueError):
                self.restore(p / "bad", m, t[-1], attempt=2)
            self.assertFalse((p / "bad").exists())

    def test_restore_copy_interruption_never_exposes_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, t = self.case(tmp)
            old = dm._copy_new

            def broken(src, dest, entry):
                if dest.name == "state.bin":
                    dest.write_bytes(b"torn")
                    raise OSError("restore interrupted")
                old(src, dest, entry)

            with patch.object(dm, "_copy_new", side_effect=broken):
                with self.assertRaisesRegex(OSError, "restore interrupted"):
                    self.restore(p / "dest", m, t[-1])
            self.assertFalse((p / "dest").exists())
            self.assertEqual(self.restore(p / "dest", m, t[-1])["step"], 3)
            with self.assertRaises(FileExistsError):
                self.restore(p / "dest", m, t[-1])

    def test_cache_only_acknowledgement_lost_on_replacement_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, _, tickets = self.case(tmp)
            # Model cache-only step-3 acknowledgement: a fresh reader sees only
            # the prior sealed step and the attempt counter, not the new files.
            fresh_root = p / "fresh-visible-mount"
            fresh_root.mkdir()
            import shutil

            shutil.copytree(m.root / "attempts", fresh_root / "attempts")
            old = tickets[0]
            new = tickets[-1]
            shutil.copytree(m.root / old.generation, fresh_root / old.generation)
            fresh = dm.DurableCheckpointMirror(fresh_root)
            with self.assertRaises(ValueError):
                self.restore(p / "latest", fresh, new)
            self.assertFalse((p / "latest").exists())
            self.assertEqual(self.restore(p / "explicit-rollback", fresh, old)["step"], 0)

    def test_middle_generation_same_size_corruption_keeps_older_good(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, m, local, t = self.case(tmp, crash=8)
            first, middle, last = t
            f = m.root / middle.generation / "state.bin"
            data = f.read_bytes()
            f.write_bytes(bytes([data[0] ^ 1]) + data[1:])
            m.publish(local, last.step, last.identity)
            self.assertEqual(self.restore(p / "latest", m, last)["step"], 6)
            with self.assertRaisesRegex(ValueError, "copied bytes"):
                self.restore(p / "bad", m, middle)
            self.assertEqual(self.restore(p / "fallback", m, first)["step"], 0)

    def test_same_shape_optimizer_parameter_swap_refused(self):
        from times_colab_helpers.full_stage import optimizer_layout, verify_optimizer_layout

        class Parameter:
            shape = (8, 8)

        a, b = Parameter(), Parameter()
        names = {"lora_A": a, "lora_B": b}
        left = optimizer_layout(names, [{"params": [a, b], "lr": 5e-5}])
        right = optimizer_layout(names, [{"params": [b, a], "lr": 5e-5}])
        with self.assertRaisesRegex(ValueError, "parameter order"):
            verify_optimizer_layout(left, right)

    def test_serialized_optimizer_ids_and_group_options_bound(self):
        from times_colab_helpers.full_stage import verify_serialized_optimizer_groups

        layout = [{"ordered_names": ["lora_A", "lora_B"], "options": {"lr": 5e-5}}]
        verify_serialized_optimizer_groups(layout, [{"params": [0, 1], "lr": 5e-5}])
        for incorrect in ({"params": [1, 0], "lr": 5e-5}, {"params": [0, 1], "lr": 2e-5}):
            with self.assertRaisesRegex(ValueError, "order or group options"):
                verify_serialized_optimizer_groups(layout, [incorrect])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--abrupt":
        p = Path(sys.argv[2])
        remote = create_remote(p)
        ToyAdam(crash=6, abrupt=True).run(
            p / "oldvm",
            mirror=remote,
            announce=lambda ticket: print(json.dumps(ticket.as_dict()), flush=True),
        )
        raise SystemExit(99)
    unittest.main(verbosity=2)
