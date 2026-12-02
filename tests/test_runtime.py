"""Real process-tree cleanup and secret-safe progress behavior."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from times_colab_helpers.exceptions import CommandError, CommandTimeoutError
from times_colab_helpers.runtime import hardware_info, run_command, sanitize_text


def process_running(pid):
    state = Path(f"/proc/{pid}/stat")
    if state.exists():
        try:
            return state.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except (OSError, IndexError):
            pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_real_command_merges_environment_and_redacts_every_surface(self):
        events = []
        log = self.root / "command.log"
        secret = "private-test-token-123456"
        with mock.patch.dict(os.environ, {"TCH_KEEP_ME": "inherited", "TCH_REMOVE_ME": "delete"}):
            result = run_command(
                [
                    sys.executable,
                    "-c",
                    "import os,sys; print(os.environ['TCH_KEEP_ME']); print('TCH_REMOVE_ME' in os.environ); print(os.environ['TCH_API_KEY']); print('stderr', file=sys.stderr)",
                ],
                env={"TCH_API_KEY": secret, "TCH_REMOVE_ME": None},
                log_path=log,
                callback=events.append,
            )
        self.assertTrue(result.ok)
        self.assertIn("inherited", result.output)
        self.assertIn("False", result.output)
        self.assertIn("stderr", result.output)
        for value in (result.output, log.read_text(), repr(events), repr(result.argv)):
            self.assertNotIn(secret, value)
        self.assertIn("[REDACTED]", result.output)
        self.assertEqual(events[0].kind, "start")
        self.assertEqual(events[-1].kind, "end")

    def test_nonzero_exit_exposes_result_and_check_false(self):
        command = [sys.executable, "-c", "print('useful failure'); raise SystemExit(7)"]
        with self.assertRaises(CommandError) as raised:
            run_command(command, callback=lambda event: None)
        self.assertEqual(raised.exception.result.returncode, 7)
        self.assertIn("useful failure", raised.exception.result.output)
        result = run_command(command, check=False, callback=lambda event: None)
        self.assertFalse(result.ok)
        self.assertEqual(result.returncode, 7)

    def test_no_shell_and_existing_log_protection(self):
        marker = self.root / "never-created"
        literal = f"$(touch {marker})"
        result = run_command(
            [sys.executable, "-c", "import sys; print(sys.argv[1])", literal], callback=lambda event: None
        )
        self.assertIn(literal, result.output)
        self.assertFalse(marker.exists())
        log = self.root / "old.log"
        log.write_text("previous evidence")
        with mock.patch("times_colab_helpers.runtime.subprocess.Popen") as spawn:
            with self.assertRaises(FileExistsError):
                run_command([sys.executable, "-V"], log_path=log)
            spawn.assert_not_called()
        self.assertEqual(log.read_text(), "previous evidence")

    @unittest.skipIf(os.name == "nt", "This test inspects POSIX process-group behavior")
    def test_timeout_stops_real_parent_and_descendant(self):
        pid_file = self.root / "child.pid"
        code = "import subprocess,sys,time,pathlib; child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); pathlib.Path(sys.argv[1]).write_text(str(child.pid)); print('ready',flush=True); time.sleep(60)"
        events = []
        with self.assertRaises(CommandTimeoutError) as raised:
            run_command(
                [sys.executable, "-c", code, str(pid_file)],
                timeout=0.4,
                heartbeat_seconds=0.05,
                callback=events.append,
            )
        self.assertLess(raised.exception.result.elapsed_seconds, 4)
        self.assertIn("ready", raised.exception.result.output)
        self.assertTrue(any(event.kind == "heartbeat" for event in events))
        child_pid = int(pid_file.read_text())
        self.assertFalse(process_running(child_pid))
        self.assertFalse(process_running(events[0].pid))

    @unittest.skipIf(os.name == "nt", "This test inspects POSIX process-group behavior")
    def test_keyboard_interrupt_from_callback_stops_descendant(self):
        pid_file = self.root / "child.pid"
        code = "import subprocess,sys,time,pathlib; child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); pathlib.Path(sys.argv[1]).write_text(str(child.pid)); print('ready',flush=True); time.sleep(60)"

        def interrupt(event):
            if event.kind == "output" and "ready" in event.message:
                raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            run_command([sys.executable, "-c", code, str(pid_file)], callback=interrupt)
        self.assertFalse(process_running(int(pid_file.read_text())))

    def test_diagnostic_tail_is_bounded(self):
        result = run_command(
            [sys.executable, "-c", "print('x'*1200000); print('final marker')"], callback=lambda event: None
        )
        self.assertLessEqual(len(result.output), 1024 * 1024)
        self.assertTrue(result.output.endswith("final marker" + os.linesep))

    def test_utf8_diagnostic_tail_is_bounded_by_bytes(self):
        result = run_command(
            [sys.executable, "-c", "print('時'*400000); print('final marker')"],
            env={"PYTHONIOENCODING": "utf-8"},
            callback=lambda event: None,
        )
        self.assertLessEqual(len(result.output.encode("utf-8")), 1024 * 1024)
        self.assertTrue(result.output.endswith("final marker" + os.linesep))

    def test_public_token_and_url_patterns_redacted(self):
        text = "hf_123456abcdef ghp_abcdefghijklmnop https://user:password@example.com/x Bearer abcdef123456"
        sanitized = sanitize_text(text, env={})
        for value in ("hf_123456abcdef", "ghp_abcdefghijklmnop", "user:password", "abcdef123456"):
            self.assertNotIn(value, sanitized)

    def test_tokenizer_control_flags_are_not_credentials(self):
        text = '{"ready": false, "enabled": true}'
        self.assertEqual(
            sanitize_text(
                text, env={"TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "true"}
            ),
            text,
        )

    def test_browser_capability_flag_is_not_a_credential(self):
        text = '{"enabled": false, "credential": "actual-secret-value"}'
        sanitized = sanitize_text(
            text,
            env={
                "ENABLE_BROWSER_CREDENTIAL_CAPABILITIES": "false",
                "BROWSER_CREDENTIAL": "actual-secret-value",
            },
        )
        self.assertEqual(sanitized, '{"enabled": false, "credential": "[REDACTED]"}')

    def test_secret_argument_is_redacted_in_result_and_output(self):
        secret = "argument-credential-123"
        result = run_command(
            [sys.executable, "-c", "import sys; print(sys.argv[2])", "--token", secret],
            callback=lambda event: None,
        )
        self.assertNotIn(secret, repr(result))

    def test_hardware_observation_without_gpu_probe(self):
        with mock.patch("times_colab_helpers.runtime.subprocess.run") as run:
            result = hardware_info(self.root, include_gpu=False)
            run.assert_not_called()
        self.assertEqual(result["gpu"]["status"], "not_requested")
        self.assertGreater(result["disk"]["free_bytes"], 0)
        self.assertEqual(result["disk"]["scope"], "mounted_filesystem")

    def test_gpu_probe_failure_is_unknown_not_zero_capacity(self):
        with (
            mock.patch("times_colab_helpers.runtime.shutil.which", return_value="nvidia-smi"),
            mock.patch(
                "times_colab_helpers.runtime.subprocess.run",
                side_effect=subprocess.TimeoutExpired("nvidia-smi", 0.1),
            ),
        ):
            result = hardware_info(self.root, probe_timeout=0.1)
        self.assertEqual(result["gpu"]["status"], "probe_failed")
        self.assertEqual(result["gpu"]["devices"], [])

    def test_validation_does_not_launch_any_process(self):
        with mock.patch("times_colab_helpers.runtime.subprocess.Popen") as spawn:
            for command in ("echo hello", [], [""]):
                with self.subTest(command=command), self.assertRaises(ValueError):
                    run_command(command)
            for value in (0, -1, float("nan"), float("inf"), True):
                with self.subTest(timeout=value), self.assertRaises(ValueError):
                    run_command([sys.executable], timeout=value)
            spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
