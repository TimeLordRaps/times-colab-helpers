"""Orchestration tests using real CLI parsers and explicit execution fixtures.

These do not claim dependency installation, GPU execution or Hub publication.
They establish that the coordinator reaches the producer's actual interfaces,
retains exact inputs and writes honest failure/cancellation/component status.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from profile_fixtures import fixture_profile

from times_colab_helpers.runtime import CommandResult
from times_colab_helpers.workflow import ColabWorkflow

PARSER_PROBE = """
import argparse,json,runpy,sys
request=json.load(sys.stdin)
original=argparse.ArgumentParser.parse_args
def capture(self,args=None,namespace=None):
    result=original(self,args,namespace)
    print(json.dumps(vars(result)))
    raise SystemExit(0)
argparse.ArgumentParser.parse_args=capture
sys.argv=[request['target'],*request['arguments']]
if request['kind']=='module':runpy.run_module(request['target'],run_name='__main__')
else:runpy.run_path(request['target'],run_name='__main__')
"""


class FixtureExecutor:
    """Produce tiny, explicitly fixture-only component receipts after CLI parsing."""

    def __init__(self, workflow, *, terminal=None, fail_phase=None, failure=None, train_status="completed"):
        self.workflow = workflow
        self.terminal = terminal
        self.fail_phase = fail_phase
        self.failure = failure or RuntimeError("fixture component failure")
        self.train_status = train_status
        self.calls = []
        self.parsed = {}

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    @staticmethod
    def python(folder):
        path = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def __call__(self, command, **kwargs):
        argv = list(map(os.fspath, command))
        phase = Path(kwargs["log_path"]).stem
        self.calls.append((phase, argv, kwargs))
        if argv[1] == "-m":
            kind, target, arguments = "module", argv[2], argv[3:]
        else:
            kind, target, arguments = "script", argv[1], argv[2:]
        probe = subprocess.run(
            [sys.executable, "-c", PARSER_PROBE],
            input=json.dumps({"kind": kind, "target": target, "arguments": arguments}),
            text=True,
            capture_output=True,
            timeout=20,
            cwd=kwargs["cwd"],
            env={**os.environ, "PYTHONPATH": str(kwargs["cwd"])},
        )
        if probe.returncode:
            raise AssertionError(f"Actual CLI rejected {phase}: {probe.stderr}")
        args = self.parsed[phase] = json.loads(probe.stdout)
        package = self.workflow.package_root
        if target.endswith("setup_extensions.py"):
            self.python(package / ".venv-release")
            if args.get("export"):
                self.python(package / ".venv-gguf-convert")
            if args.get("native"):
                self.python(package / ".venv-harness")
        elif target.endswith("rlvr_setup.py"):
            folder = Path(args["environment"])
            interpreter = self.python(folder)
            self.write(
                folder / "rlvr_setup_receipt.json",
                {
                    "status": "ready",
                    "python": str(interpreter),
                    "fixture_only": True,
                    "native_cuda_probe_performed": True,
                    "runtime": {"vnu_jar": str(folder / "vnu.jar"), "acorn_module": str(folder / "acorn")},
                },
            )
        elif target.endswith("publish_extensions"):
            if args.get("download_native"):
                Path(args["download_native"]).mkdir(parents=True, exist_ok=True)
            elif not args.get("preflight_only"):
                component = self.terminal or {"status": "implemented_not_run"}
                if args.get("rlvr_report"):
                    current = json.loads(Path(args["rlvr_report"]).read_text())
                    component = {
                        "status": current["status"],
                        "report_path": "experiments/fixture/report.json",
                    }
                self.write(
                    self.workflow.publication_dir / "extensions_release_receipt.json",
                    {
                        "verified": True,
                        "private": True,
                        "fixture_only": True,
                        "url": "https://example.invalid/fixture-private-model",
                        "components": {"rlvr_rsi": component},
                    },
                )
        elif target.endswith("rlvr_prepare"):
            Path(args["destination"]).mkdir(parents=True, exist_ok=True)
        elif target.endswith("rlvr_train"):
            runtime = json.loads(Path(args["config"]).read_text())
            expected = self.workflow.rl_environment
            if runtime["verification"]["vnu_jar"] != str(expected / "vnu.jar"):
                raise AssertionError("Actual resolved Nu validator path was not forwarded.")
            if runtime["verification"]["acorn_module"] != str(expected / "acorn"):
                raise AssertionError("Actual resolved Acorn module path was not forwarded.")
            if args["drive_root"] != str(self.workflow.drive_root):
                raise AssertionError("Recovery state was routed away from selected Drive root.")
            self.write(
                Path(args["report_dir"]) / "rlvr_report.json",
                {
                    "status": self.train_status,
                    "fixture_only": True,
                    "optimizer_steps": 0 if self.train_status == "no_learning" else 1,
                },
            )
        elif target.endswith("gguf"):
            self.write(
                Path(args["output"]) / "gguf_manifest.json", {"status": "verified", "fixture_only": True}
            )
        elif target.endswith("benchmark_mirror"):
            if not args.get("native_manifest") or not Path(args["native_manifest"]).is_file():
                raise AssertionError("Mirror must receive the bundled native source manifest explicitly.")
            self.write(
                Path(args["output"]) / "benchmark_mirror_receipt.json",
                {"status": "pending", "fixture_only": True},
            )
        if phase == self.fail_phase:
            raise self.failure
        return CommandResult(
            tuple(argv), 0, 0.0, "fixture executor; no external operation", kwargs["log_path"]
        )


class WorkflowOrchestration(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        profile, _ = fixture_profile(self.root)
        self.workflow = ColabWorkflow(
            self.root / "work",
            drive_root=self.root / "drive",
            profile=profile,
            python=sys.executable,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def latest_report(self):
        paths = sorted((self.workflow.work_dir / "logs").glob("*/run_report.json"))
        self.assertTrue(paths)
        return json.loads(paths[-1].read_text())

    def run_fixture(self, executor, **options):
        with (
            patch("times_colab_helpers.workflow.run_command", executor),
            patch.object(self.workflow, "_drive_and_gpu") as hardware,
            redirect_stdout(io.StringIO()),
        ):
            result = self.workflow.run_all(token="fixture-HF-token", **options)
        return result, hardware

    def test_construction_and_plan_do_not_create_work_or_resolve_credentials(self):
        with (
            patch("times_colab_helpers.workflow.huggingface_token", side_effect=AssertionError("auth")),
            patch("times_colab_helpers.workflow.run_command", side_effect=AssertionError("process")),
        ):
            plan = self.workflow.plan()
        self.assertFalse(self.workflow.work_dir.exists())
        self.assertTrue(plan["actions"]["registered_rl_rsi"])
        self.assertEqual(plan["model_weights_publication"], "not_invoked")

    def test_actual_conversion_parser_accepts_setup_command(self):
        executor = FixtureExecutor(self.workflow)
        with patch("times_colab_helpers.workflow.run_command", executor), redirect_stdout(io.StringIO()):
            interpreter = self.workflow.setup("conversion")
        self.assertTrue(interpreter.is_file())
        self.assertTrue(executor.parsed["conversion_setup"]["export"])
        self.assertEqual(self.latest_report()["status"], "completed")

    def test_registered_run_routes_resolved_validators_and_drive_then_publishes_report(self):
        executor = FixtureExecutor(self.workflow)
        result, hardware = self.run_fixture(executor)
        self.assertTrue(result.completed)
        hardware.assert_called_once()
        phases = [item[0] for item in executor.calls]
        self.assertEqual(
            phases,
            [
                "operator_setup",
                "private_source_access",
                "publish_sources",
                "rl_runtime_setup",
                "prepare_native_checkpoint",
                "prepare_frozen_base",
                "rlvr_rsi_experiment",
                "publish_rlvr_report",
            ],
        )
        self.assertEqual(result.report["rlvr_rsi"]["status"], "completed")
        self.assertNotIn("fixture-HF-token", result.report_path.read_text())
        self.assertEqual(self.workflow._environment, {})
        self.assertIsNone(self.workflow._report)

    def test_exact_terminal_report_reuse_skips_gpu_setup_and_downloads(self):
        executor = FixtureExecutor(
            self.workflow,
            terminal={
                "status": "no_learning",
                "report_path": "experiments/exact/report.json",
                "experiment_id": "fixture-exact-id",
            },
        )
        result, hardware = self.run_fixture(executor)
        hardware.assert_not_called()
        self.assertEqual(
            [item[0] for item in executor.calls],
            ["operator_setup", "private_source_access", "publish_sources"],
        )
        self.assertTrue(result.report["rlvr_rsi"]["terminal_run_reused"])
        self.assertFalse(result.report["rlvr_rsi"]["gpu_work_started_this_invocation"])

    def test_no_learning_is_preserved_as_a_distinct_normal_terminal_outcome(self):
        executor = FixtureExecutor(self.workflow, train_status="no_learning")
        result, _ = self.run_fixture(executor)
        self.assertTrue(result.completed)
        self.assertEqual(result.report["rlvr_rsi"]["status"], "no_learning")
        self.assertEqual(result.report["rlvr_rsi"]["optimizer_steps"], 0)

    def test_training_failure_retains_partial_report_and_original_exception(self):
        executor = FixtureExecutor(self.workflow, fail_phase="rlvr_rsi_experiment", train_status="failed")
        with self.assertRaisesRegex(RuntimeError, "fixture component failure"):
            self.run_fixture(executor)
        result = self.latest_report()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["rlvr_rsi"]["status"], "failed")
        self.assertEqual(result["phases"]["publish_rlvr_report"]["status"], "completed")
        self.assertIsNone(self.workflow._report)

    def test_cancellation_retains_report_without_starting_a_final_upload(self):
        executor = FixtureExecutor(
            self.workflow,
            fail_phase="rlvr_rsi_experiment",
            failure=KeyboardInterrupt(),
            train_status="failed",
        )
        with self.assertRaises(KeyboardInterrupt):
            self.run_fixture(executor)
        result = self.latest_report()
        self.assertEqual(result["status"], "cancelled")
        self.assertNotIn("publish_rlvr_report", result["phases"])
        self.assertEqual(self.workflow._environment, {})

    def test_failed_authentication_marks_the_run_failed_and_clears_state(self):
        with (
            patch("times_colab_helpers.workflow.huggingface_token", side_effect=RuntimeError("auth failed")),
            self.assertRaisesRegex(RuntimeError, "auth failed"),
        ):
            self.workflow.run_all()
        self.assertEqual(self.latest_report()["status"], "failed")
        self.assertIsNone(self.workflow._report)
        self.assertEqual(self.workflow._environment, {})

    def test_cancelled_authentication_records_cancelled(self):
        with (
            patch("times_colab_helpers.workflow.huggingface_token", side_effect=KeyboardInterrupt()),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.workflow.run_all()
        self.assertEqual(self.latest_report()["status"], "cancelled")
        self.assertIsNone(self.workflow._report)

    def test_standalone_setup_cancellation_is_not_mislabeled_failed(self):
        executor = FixtureExecutor(self.workflow, fail_phase="operator_setup", failure=KeyboardInterrupt())
        with (
            patch("times_colab_helpers.workflow.run_command", executor),
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.workflow.setup("operator")
        self.assertEqual(self.latest_report()["status"], "cancelled")
        self.assertIsNone(self.workflow._report)

    def test_disabled_publication_never_invokes_write_or_preflight_operations(self):
        executor = FixtureExecutor(self.workflow)
        result, _ = self.run_fixture(executor, publish=False)
        phases = [item[0] for item in executor.calls]
        self.assertNotIn("publish_sources", phases)
        self.assertNotIn("private_source_access", phases)
        self.assertNotIn("publish_rlvr_report", phases)
        self.assertIn("prepare_native_checkpoint", phases)
        self.assertTrue(result.completed)

    def test_optional_gguf_and_drive_mirror_use_real_flags_and_explicit_manifest(self):
        executor = FixtureExecutor(self.workflow)
        auth = SimpleNamespace(authenticate_user=lambda: None)
        colab = SimpleNamespace(auth=auth)
        with patch.dict(sys.modules, {"google.colab": colab}):
            result, _ = self.run_fixture(
                executor, rl=False, gguf=True, mirror_benchmarks=True, campaign_folder_id="explicit-folder"
            )
        self.assertTrue(result.completed)
        self.assertTrue(executor.parsed["conversion_setup"]["export"])
        mirror = next(item for item in executor.calls if item[0] == "original_benchmark_mirror")
        self.assertEqual(mirror[2]["env"]["RL43D_CAMPAIGN_DRIVE_FOLDER_ID"], "explicit-folder")
        self.assertIn("--native-manifest", mirror[1])

    def test_repeated_runs_keep_separate_reports_and_reuse_workspace_sources(self):
        executor = FixtureExecutor(self.workflow)
        first, _ = self.run_fixture(executor, rl=False, publish=False)
        source = self.workflow.package_root / "harness/contracts.py"
        timestamp = source.stat().st_mtime_ns
        second, _ = self.run_fixture(executor, rl=False, publish=False)
        self.assertNotEqual(first.report_path, second.report_path)
        self.assertTrue(first.report_path.is_file())
        self.assertEqual(source.stat().st_mtime_ns, timestamp)
        self.assertEqual(first.report["status"], "completed")

    def test_mcp_and_scene_factories_use_native_weights_and_available_rl_interpreter(self):
        self.workflow.prepare()
        interpreter = FixtureExecutor.python(self.workflow.rl_environment)
        agent = self.workflow.agent()
        self.assertEqual(agent.model_dir, self.workflow.native_dir)
        self.assertEqual(agent.executable(), str(interpreter))
        server = self.workflow.mcp()
        self.assertEqual(server.options["model_dir"], str(self.workflow.native_dir))
        self.assertEqual(server.options["worker_python"], str(interpreter))
        config = server.client_config()["mcpServers"]["scene-agent"]
        self.assertEqual(
            config["env"]["PLAYWRIGHT_BROWSERS_PATH"], str(self.workflow.rl_environment / "browser")
        )
        experiment = self.workflow.rl_experiment()
        self.assertEqual(experiment.executable(), str(interpreter))


if __name__ == "__main__":
    unittest.main()
