"""Offline tests; no torch, notebook execution, network, or private data."""

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from times_colab_helpers.full_stage import FullConfig, _lock, run_full

IDENTITY = {"model": "fixture", "data": "fixture", "validation": "fixed"}
CFG = FullConfig(17, epochs=2, accumulation=4, max_steps=10, checkpoint_every=3)


class ToyAdam:
    """Real scalar AdamW optimization with seeded stochastic perturbation."""

    def __init__(self, crash=None, abrupt=False):
        self.r = random.Random(901)
        self.x = 0.37
        self.m = self.v = 0.0
        self.step = 0
        self.trace = []
        self.crash = crash
        self.abrupt = abrupt

    def update(self, ids):
        next_step = self.step + 1
        if next_step == self.crash:
            if self.abrupt:
                os._exit(17)
            raise KeyboardInterrupt("synthetic interrupt")
        self.step = next_step
        self.trace.append(list(ids))
        grad = sum(2 * (self.x - (i / 17)) + (self.r.random() - 0.5) * 0.03 for i in ids) / len(ids)
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        mh = self.m / (1 - 0.9**self.step)
        vh = self.v / (1 - 0.999**self.step)
        self.x = self.x * 0.999 - 0.01 * mh / (math.sqrt(vh) + 1e-8)

    def snapshot(self):
        return dict(x=self.x, m=self.m, v=self.v, step=self.step, trace=self.trace, rng=self.r.getstate())

    def save(self, path):
        path.write_text(json.dumps(self.snapshot(), separators=(",", ":")))

    def load(self, path, step):
        d = json.loads(path.read_text())
        if d["step"] != step:
            raise ValueError("invalid cursor")
        self.r.setstate((d["rng"][0], tuple(d["rng"][1]), d["rng"][2]))
        for name in ("x", "m", "v", "step", "trace"):
            setattr(self, name, d[name])

    def run(self, root, resume=False, config=CFG, identity=IDENTITY, **kw):
        return run_full(
            root,
            config,
            identity,
            resume=resume,
            initialize=lambda: None,
            update=self.update,
            save=self.save,
            load=self.load,
            finish=lambda root, step: {"loss": (self.x - 0.5) ** 2},
            **kw,
        )


def test_expected_identity_is_independent_and_mode_bound():
    from times_colab_helpers import full_stage_identity

    assert full_stage_identity(CFG, {"model": "fixture", "shape": (1, 2)}) == full_stage_identity(
        CFG, {"shape": [1, 2], "model": "fixture"}
    )
    assert full_stage_identity(CFG, IDENTITY) != full_stage_identity(CFG, IDENTITY, mirrored=True)
    with unittest.TestCase().assertRaises(ValueError):
        full_stage_identity(CFG, {"bad": float("nan")})


@unittest.skipUnless(os.name == "posix" and hasattr(os, "O_NOFOLLOW"), "requires POSIX journal")
class FullStageTests(unittest.TestCase):
    def test_true_process_death_and_restart_match_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            uninterrupted = ToyAdam()
            ref = uninterrupted.run(p / "reference")
            stopped = subprocess.run([sys.executable, "-B", __file__, "--abrupt", str(p / "cut")])
            self.assertEqual(stopped.returncode, 17)
            self.assertTrue((p / "cut/step-000000003").is_dir())
            self.assertFalse((p / "cut/step-000000006").exists())
            resumed = ToyAdam()
            result = resumed.run(p / "cut", resume=True)
            self.assertEqual(result["result"], ref["result"])
            self.assertEqual(resumed.snapshot(), uninterrupted.snapshot())
            self.assertEqual(
                (p / "cut/step-000000010/state.bin").read_bytes(),
                (p / "reference/step-000000010/state.bin").read_bytes(),
            )

    def test_every_row_once_each_epoch_and_partial_tail(self):
        batches = list(CFG.batches())
        for epoch in range(2):
            b = batches[epoch * 5 : (epoch + 1) * 5]
            self.assertEqual(sorted(i for _, seq in b for i in seq), list(range(17)))
            self.assertEqual(len(b[-1][1]), 1)
        self.assertEqual(list(CFG.batches(3)), batches[3:])

    def test_nondefault_step_limit(self):
        c = FullConfig(17, max_steps=2, checkpoint_every=1)
        self.assertEqual([i for i, _ in c.batches()], [1, 2])

    def test_wrong_identity_and_existing_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with self.assertRaises(KeyboardInterrupt):
                ToyAdam(crash=5).run(root)
            with self.assertRaisesRegex(ValueError, "identity"):
                ToyAdam().run(root, resume=True, identity={"other": True})
            with self.assertRaises(FileExistsError):
                ToyAdam().run(root)

    def test_corrupt_latest_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with self.assertRaises(KeyboardInterrupt):
                ToyAdam(crash=5).run(root)
            (root / "step-000000003/state.bin").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "integrity"):
                ToyAdam().run(root, resume=True)

    def test_partial_save_keeps_prior_commit(self):
        class FailingSave(ToyAdam):
            def save(self, path):
                super().save(path)
                if self.step == 6:
                    raise OSError("synthetic write failure")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with self.assertRaisesRegex(OSError, "write failure"):
                FailingSave().run(root)
            self.assertTrue((root / "step-000000003").is_dir())
            self.assertFalse((root / "step-000000006").exists())
            self.assertEqual(ToyAdam().run(root, resume=True)["step"], 10)

    def test_completed_run_never_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            ToyAdam().run(root)
            with self.assertRaisesRegex(ValueError, "already complete"):
                ToyAdam().run(root, resume=True)

    def test_cooperative_budget_stop_keeps_step_and_future_resume(self):
        class Timer:
            t = 0

            def __call__(self):
                self.t += 1
                return self.t

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            cfg = FullConfig(17, epochs=2, max_steps=10, checkpoint_every=3, attempt_seconds=3)
            self.assertEqual(ToyAdam().run(root, config=cfg, clock=Timer())["status"], "budget_stop")
            self.assertTrue((root / "step-000000002").is_dir())
            self.assertEqual(ToyAdam().run(root, config=cfg, resume=True, clock=lambda: 0)["step"], 10)

    def test_attempt_limit_persisted_even_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            cfg = FullConfig(17, max_steps=4, checkpoint_every=2, max_attempts=1)
            with self.assertRaises(KeyboardInterrupt):
                ToyAdam(crash=3).run(root, config=cfg)
            with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                ToyAdam().run(root, config=cfg, resume=True)

    def test_concurrent_writer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with self.assertRaises(KeyboardInterrupt):
                ToyAdam(crash=5).run(root)
            with _lock(root):
                with self.assertRaisesRegex(RuntimeError, "writer"):
                    ToyAdam().run(root, resume=True)

    def test_checkpoint_symlink_rejected_before_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with self.assertRaises(KeyboardInterrupt):
                ToyAdam(crash=5).run(root)
            p = root / "step-000000003/state.bin"
            p.rename(p.with_name("copy"))
            p.symlink_to(p.with_name("copy"))
            with self.assertRaisesRegex(ValueError, "ordinary"):
                ToyAdam().run(root, resume=True)

    def test_fresh_empty_root_refuses_and_missing_checkpoint_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            with self.assertRaises(FileExistsError):
                ToyAdam().run(root)

            class Early(ToyAdam):
                def save(self, path):
                    raise OSError("first save failed")

            absent = Path(tmp) / "other"
            with self.assertRaises(OSError):
                Early().run(absent)
            with self.assertRaisesRegex(ValueError, "no committed checkpoint"):
                ToyAdam().run(absent, resume=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--abrupt":
        ToyAdam(crash=6, abrupt=True).run(Path(sys.argv[2]))
        raise SystemExit(99)
    unittest.main(verbosity=2)
