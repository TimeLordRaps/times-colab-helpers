"""Contract checks against the shipped CLIs plus real, CPU-only local operations."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from times_colab_helpers._commands import ProfileCommand, RunResult
from times_colab_helpers.benchmarks import Benchmark
from times_colab_helpers.exceptions import CommandError
from times_colab_helpers.gguf import GGUFModel
from times_colab_helpers.html import extract_complete_html, remaining_generation_budget
from times_colab_helpers.mcp import MCPServer
from times_colab_helpers.rlvr import RLExperiment, group_advantages, score_result
from times_colab_helpers.scenes import SceneAgent

PARSER_PROBE = """
import argparse,json,runpy,sys
request=json.load(sys.stdin)
original=argparse.ArgumentParser.parse_args
def capture(self,args=None,namespace=None):
    result=original(self,args,namespace)
    print(json.dumps(vars(result)))
    raise SystemExit(0)
argparse.ArgumentParser.parse_args=capture
sys.argv=[request['module'],*request['arguments']]
runpy.run_module(request['module'],run_name='__main__')
"""


class PublicAPIContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        bundled = files("times_colab_helpers") / "_profiles" / "rl43d_v6621" / "source"
        cls.profile = cls.root / "profile"
        shutil.copytree(str(bundled), cls.profile)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(dir=self.root))

    def parse(self, module, arguments):
        """Have the real producer's argparse parser consume exact adapter args."""
        result = subprocess.run(
            [sys.executable, "-c", PARSER_PROBE],
            input=json.dumps({"module": module, "arguments": list(arguments)}),
            text=True,
            cwd=self.profile,
            capture_output=True,
            timeout=20,
            env={**os.environ, "PYTHONPATH": str(self.profile)},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def probe_invocation(self, module, args, **kwargs):
        parsed = self.parse(module, args)
        self.parsed = parsed
        self.invocation_options = kwargs
        output = Path(parsed.get("output") or parsed.get("report_dir"))
        output.mkdir(parents=True, exist_ok=True)
        filename = (
            "gguf_manifest.json"
            if parsed.get("command") == "export"
            else "rlvr_report.json"
            if module.endswith("rlvr_train")
            else "report.json"
            if module.endswith("benchmark")
            else "result.json"
        )
        (output / filename).write_text(json.dumps({"success": True, "status": "completed"}))

    def test_native_default_budget_is_unlimited_beyond_actual_context(self):
        agent = SceneAgent(self.profile, self.folder / "model", python=sys.executable)
        with patch.object(agent, "invoke", side_effect=self.probe_invocation):
            agent.generate("A red cube", output=self.folder / "generation")
        self.assertIsNone(self.parsed["max_new_tokens"])
        self.assertIsNone(self.parsed["max_seconds"])
        self.assertEqual(self.parsed["model_dir"], str(self.folder / "model"))

    def test_native_run_preserves_explicit_large_budget_and_render_repairs(self):
        agent = SceneAgent(self.profile, python=sys.executable)
        with patch.object(agent, "invoke", side_effect=self.probe_invocation):
            agent.run(
                "A blue cube",
                output=self.folder / "run",
                max_new_tokens=100000,
                max_seconds=7200,
                repair_attempts=2,
                thinking=False,
            )
        self.assertEqual(self.parsed["max_new_tokens"], 100000)
        self.assertEqual(self.parsed["repair_attempts"], 2)
        self.assertFalse(self.parsed["thinking"])

    def test_generation_rejects_bad_budgets_before_starting_a_process(self):
        agent = SceneAgent(self.profile)
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid), patch.object(agent, "invoke") as execute:
                with self.assertRaises(ValueError):
                    agent.generate("A scene", max_new_tokens=invalid)
                execute.assert_not_called()

    def test_gguf_generate_uses_native_context_by_default(self):
        model = GGUFModel(self.profile, python=sys.executable)
        with patch.object(model, "invoke", side_effect=self.probe_invocation):
            model.generate(
                "A sphere",
                manifest=self.folder / "gguf_manifest.json",
                tokenizer_dir=self.folder / "tokenizer",
                output=self.folder / "gguf",
            )
        self.assertIsNone(self.parsed["context_size"])
        self.assertIsNone(self.parsed["max_new_tokens"])
        self.assertIsNone(self.parsed["max_seconds"])

    def test_gguf_export_passes_the_real_converter_arguments(self):
        model = GGUFModel(self.profile, python=sys.executable)
        with patch.object(model, "invoke", side_effect=self.probe_invocation):
            model.export(
                self.folder / "native",
                self.folder / "export",
                converter_python=sys.executable,
                max_seconds=18000,
            )
        self.assertEqual(self.parsed["max_seconds"], 18000)
        self.assertEqual(self.parsed["converter_python"], sys.executable)

    def test_mcp_configuration_matches_the_real_parser_and_contains_no_secrets(self):
        server = MCPServer(
            self.profile,
            python=sys.executable,
            max_new_tokens=131072,
            environment={"HF_TOKEN": "test-secret-not-for-client-config"},
        )
        config = server.client_config()["mcpServers"]["scene-agent"]
        parsed = self.parse("release_tools.mcp_server", config["args"][1:])
        self.assertEqual(parsed["max_new_tokens"], 131072)
        self.assertIsNone(parsed["max_seconds"])
        self.assertNotIn("test-secret", json.dumps(config))

    def test_mcp_default_has_no_token_or_generation_time_cap(self):
        config = MCPServer(self.profile).client_config()["mcpServers"]["scene-agent"]
        self.assertNotIn("--max-new-tokens", config["args"])
        self.assertNotIn("--max-seconds", config["args"])

    def test_mcp_client_keeps_browser_controls_without_credential_values(self):
        server = MCPServer(
            self.profile,
            environment={
                "PLAYWRIGHT_BROWSERS_PATH": str(self.folder / "browser"),
                "TOKENIZERS_PARALLELISM": "false",
                "HF_TOKEN": "private-credential",
                "UNRELATED_SETTING": "not-a-client-setting",
            },
        )
        config = server.client_config("custom-name")["mcpServers"]["custom-name"]
        self.assertEqual(config["env"]["PLAYWRIGHT_BROWSERS_PATH"], str(self.folder / "browser"))
        self.assertEqual(config["env"]["TOKENIZERS_PARALLELISM"], "false")
        self.assertNotIn("HF_TOKEN", config["env"])
        self.assertNotIn("private-credential", json.dumps(config))
        self.assertNotIn("UNRELATED_SETTING", config["env"])

    def test_rl_adapter_reaches_the_real_six_required_path_arguments(self):
        experiment = RLExperiment(self.profile, python=sys.executable)
        with patch.object(experiment, "invoke", side_effect=self.probe_invocation):
            experiment.run(
                native_dir=self.folder / "native",
                base_dir=self.folder / "base",
                drive_root=self.folder / "drive",
                report_dir=self.folder / "reports",
            )
        self.assertEqual(self.parsed["package_root"], str(self.profile))
        self.assertEqual(self.parsed["drive_root"], str(self.folder / "drive"))
        self.assertNotIn("timeout", self.invocation_options)

    def test_visual_rejudge_is_explicit_and_keeps_credentials_out_of_argv(self):
        benchmark = Benchmark(self.profile, python=sys.executable)
        with patch.object(benchmark, "invoke", side_effect=self.probe_invocation):
            benchmark.rejudge(
                self.folder / "bundle",
                self.folder / "judge",
                endpoint="https://example.test/v1/chat/completions",
                judge_model="frozen-vision-judge",
                mode="vision",
            )
        self.assertEqual(self.parsed["mode"], "vision")
        self.assertEqual(self.parsed["api_key_env"], "JUDGE_API_KEY")

    def test_real_pending_mirror_never_invents_benchmark_scores(self):
        owner_manifest = (
            Path(__file__).resolve().parents[1] / "profiles/rl43d-owner-v6621/native_source_manifest.json"
        )
        if not owner_manifest.is_file():
            self.skipTest("The exact native evidence fixture is intentionally private.")
        benchmark = Benchmark(self.profile, python=sys.executable)
        with redirect_stdout(io.StringIO()):
            result = benchmark.mirror(self.folder / "pending", native_manifest=owner_manifest)
        self.assertEqual(result.status, "pending")
        self.assertFalse(result.success)
        self.assertIsNone(result.report["comparison"])
        self.assertFalse(result.report["policy_or_judge_execution_performed"])
        self.assertEqual(result.report["inspection_status"], "not_inspected")
        self.assertTrue(Path(result.report["bundle_dir"]).is_dir())

    def test_real_missing_model_diagnostic_retains_its_failure_report(self):
        agent = SceneAgent(self.profile, self.folder / "missing-model", python=sys.executable)
        output = self.folder / "doctor"
        with redirect_stdout(io.StringIO()), self.assertRaises(CommandError):
            agent.doctor(output=output)
        report = json.loads((output / "result.json").read_text())
        self.assertFalse(report["success"])
        self.assertIn(report["status"], {"not_ready", "error"})

    def test_drive_collection_requires_an_explicit_valid_folder(self):
        benchmark = Benchmark(self.profile)
        with patch.object(benchmark, "invoke") as execute:
            with self.assertRaises(ValueError):
                benchmark.mirror(self.folder / "mirror", campaign_folder_id="")
            with self.assertRaises(ValueError):
                benchmark.mirror(
                    self.folder / "mirror", source_output=self.folder, campaign_folder_id="folder-id"
                )
            execute.assert_not_called()

    def test_stdio_adapter_preserves_protocol_bytes_without_progress_banners(self):
        root = self.folder / "stdio-profile"
        (root / "release_tools").mkdir(parents=True)
        (root / "release_tools" / "mcp_server.py").write_text(
            "import sys\nsys.stdout.write(sys.stdin.read())\n"
        )
        package_parent = str(Path(__file__).resolve().parents[1] / "src")
        script = "from times_colab_helpers.mcp import MCPServer; import sys; sys.exit(MCPServer(sys.argv[1],python=sys.executable).serve())"
        packet = '{"jsonrpc":"2.0","id":7,"method":"initialize"}\n'
        result = subprocess.run(
            [sys.executable, "-c", script, str(root)],
            input=packet,
            text=True,
            capture_output=True,
            timeout=10,
            env={**os.environ, "PYTHONPATH": package_parent},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, packet)
        self.assertEqual(result.stderr, "")

    def test_explicit_virtual_environment_python_is_not_resolved_to_host(self):
        if os.name == "nt":
            self.skipTest("POSIX interpreter symlink contract")
        executable = self.folder / "venv-python"
        executable.symlink_to(sys.executable)
        runner = ProfileCommand(self.profile, python=executable)
        self.assertEqual(runner.executable(), str(executable))


class HTMLAndRewards(unittest.TestCase):
    HTML = '<!doctype html><html><body><script>let x="<think>";</script></body></html>'

    def test_final_document_selected_after_html_examples_in_thinking(self):
        response = "<think>Example: <html><body>draft</body></html></think>\n```html\n" + self.HTML + "\n```"
        self.assertEqual(extract_complete_html(response), self.HTML)

    def test_unclosed_or_orphan_thinking_is_rejected(self):
        self.assertEqual(extract_complete_html("<think>draft " + self.HTML), "")
        self.assertEqual(extract_complete_html("</think>" + self.HTML), "")
        self.assertEqual(extract_complete_html("<think><think>nested</think>" + self.HTML), "")

    def test_inherited_template_opening_is_explicit(self):
        response = "Working through the scene.</think>\n" + self.HTML
        self.assertEqual(extract_complete_html(response), "")
        self.assertEqual(extract_complete_html(response, inherited_thinking_open=True), self.HTML)

    def test_multiple_html_documents_are_rejected(self):
        self.assertEqual(extract_complete_html(self.HTML + self.HTML), "")

    def test_remaining_context_has_no_artificial_8192_or_65536_limit(self):
        self.assertEqual(remaining_generation_budget(262144, 1000), 261144)
        self.assertEqual(remaining_generation_budget(262144, 1000, 100000), 100000)
        with self.assertRaises(ValueError):
            remaining_generation_budget(1000, 1000)

    def test_unknowns_do_not_change_group_statistics_or_get_negative_rewards(self):
        self.assertIsNone(score_result({"outcome": "unknown"}, {}))
        result = group_advantages([-1.0, None, 2.0])
        self.assertEqual(result["mask"], [True, False, True])
        self.assertEqual(result["advantages"], [-1.0, 0.0, 1.0])
        self.assertEqual(result["mean"], 0.5)
        self.assertFalse(group_advantages([2.0, None, 2.0])["useful"])

    def test_thinking_length_bonus_then_increasing_penalty(self):
        def reward(tokens):
            return score_result({"outcome": "accepted", "thinking_tokens": tokens, "C": 1.0, "J": 1.0}, {})

        self.assertGreater(reward(16384), reward(8192))
        self.assertLess(reward(32768), reward(16384))
        self.assertGreater(reward(32768) - reward(49152), reward(16384) - reward(32768))

    def test_result_html_requires_success_and_output_containment(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            html = folder / "scene.html"
            html.write_text(self.HTML)
            result = RunResult(folder, {"success": True, "html_path": str(html)}, folder / "result.json")
            self.assertEqual(result.html, self.HTML)
            with self.assertRaises(RuntimeError):
                RunResult(folder, {"success": False}, folder / "result.json").html
            with self.assertRaises(ValueError):
                RunResult(
                    folder / "other", {"success": True, "html_path": str(html)}, folder / "result.json"
                ).html


if __name__ == "__main__":
    unittest.main()
