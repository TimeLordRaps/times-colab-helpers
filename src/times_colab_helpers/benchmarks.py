"""Preserve original benchmark evidence and explicitly request LM rejudging."""

from __future__ import annotations

import os
import re
from typing import Mapping
from urllib.parse import urlsplit

from ._commands import ProfileCommand, RunResult, absolute, choice, option, positive_integer, positive_seconds


class Benchmark(ProfileCommand):
    """Operate the profile's original-evidence mirror and separate rejudge protocol.

    ``mirror`` and ``verify`` do not generate missing samples or invent scores.
    Only ``rejudge`` contacts an explicitly chosen judge endpoint. The preserved
    scientific workflow and RL experiment provide their own generation/evaluation
    stages; a rejudge is not a substitute for those experiments.
    """

    def __init__(
        self,
        package_root: str | os.PathLike[str],
        *,
        python: str | os.PathLike[str] | None = None,
        environment: Mapping[str, str | None] | None = None,
    ) -> None:
        super().__init__(package_root, python=python, environment=environment)

    def mirror(
        self,
        output: str | os.PathLike[str],
        *,
        source_output: str | os.PathLike[str] | None = None,
        native_manifest: str | os.PathLike[str] | None = None,
        observation_json: str | os.PathLike[str] | None = None,
        campaign_folder_id: str | None = None,
    ) -> RunResult:
        """Collect exact existing evidence or record an honest pending status.

        ``campaign_folder_id`` explicitly selects authenticated Drive collection
        and is mutually exclusive with local ``source_output``. Drive collection
        uses existing application-default credentials without opening a prompt.
        With neither source, this creates a not-inspected/pending report.
        """
        if source_output is not None and campaign_folder_id is not None:
            raise ValueError("Choose local source_output or campaign_folder_id, not both.")
        if campaign_folder_id is not None and (
            not isinstance(campaign_folder_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", campaign_folder_id)
        ):
            raise ValueError("campaign_folder_id must be a nonempty Google Drive folder ID.")
        destination = absolute(output)
        manifest = (
            absolute(native_manifest)
            if native_manifest is not None
            else (self.package_root / "release_tools" / "native_source_manifest.json")
        )
        args = ["--output", str(destination), "--native-manifest", str(manifest)]
        option(args, "source_output", absolute(source_output) if source_output is not None else None)
        option(args, "observation_json", absolute(observation_json) if observation_json is not None else None)
        env: dict[str, str | None] = {}
        if campaign_folder_id is not None:
            args.append("--collect-drive")
            env["RL43D_CAMPAIGN_DRIVE_FOLDER_ID"] = campaign_folder_id
        self.invoke(
            "release_tools.benchmark_mirror", args, operation="benchmark_mirror", extra_environment=env
        )
        return self.result(destination, "benchmark_mirror_receipt.json")

    def verify(self, bundle: str | os.PathLike[str]) -> RunResult:
        """Verify a complete existing mirror locally; no endpoint requests."""
        destination = absolute(bundle)
        self.invoke(
            "release_tools.benchmark", ["verify", "--bundle", str(destination)], operation="benchmark_verify"
        )
        return self.result(destination, "report.json")

    def report(self, output: str | os.PathLike[str]) -> RunResult:
        """Recompute an existing rejudge's status from retained call records."""
        destination = absolute(output)
        self.invoke(
            "release_tools.benchmark", ["report", "--output", str(destination)], operation="benchmark_report"
        )
        return self.result(destination, "report.json")

    def rejudge(
        self,
        bundle: str | os.PathLike[str],
        output: str | os.PathLike[str],
        *,
        endpoint: str,
        judge_model: str,
        mode: str,
        api_key_env: str = "JUDGE_API_KEY",
        judge_revision: str | None = None,
        timeout: float = 120,
        max_output_tokens: int = 4096,
        response_format: str = "json_schema",
    ) -> RunResult:
        """Explicitly send recorded evidence to an LM judge.

        ``mode='vision'`` judges actual rendered captures; ``mode='code'`` judges
        static implementation only. Unknown judgments stay unknown. Credentials
        are read from the named environment variable, never from command text.
        The output budget here applies to the judge's structured JSON response,
        independently of the scene agent's remaining-context generation budget.
        """
        choice(mode, ("vision", "code"), "mode")
        choice(response_format, ("json_schema", "json_object"), "response_format")
        positive_seconds(timeout, "timeout")
        positive_integer(max_output_tokens, "max_output_tokens")
        if not isinstance(judge_model, str) or not judge_model.strip():
            raise ValueError("judge_model must be nonempty text.")
        if not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
            raise ValueError("api_key_env must name an environment variable, not contain a credential.")
        url = urlsplit(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not url.path.endswith("/chat/completions")
        ):
            raise ValueError(
                "Provide a credential-free /chat/completions endpoint without query or fragment."
            )
        if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Remote judge endpoints require HTTPS.")
        destination = absolute(output)
        args = ["rejudge", "--bundle", str(absolute(bundle)), "--output", str(destination)]
        for name, value in {
            "endpoint": endpoint,
            "judge_model": judge_model,
            "mode": mode,
            "api_key_env": api_key_env,
            "judge_revision": judge_revision,
            "timeout": timeout,
            "max_output_tokens": max_output_tokens,
            "response_format": response_format,
        }.items():
            option(args, name, value)
        self.invoke("release_tools.benchmark", args, operation="benchmark_rejudge")
        return self.result(destination, "report.json")
