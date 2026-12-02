"""Real offline scientific configuration plus extraction boundary regressions."""

import ast
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from times_colab_helpers.exceptions import IntegrityError
from times_colab_helpers.scientific import ScientificWorkflow

PROFILE = Path(__file__).resolve().parents[1] / "profiles" / "rl43d-scientific-v6619"
CAMPAIGN = "48b8a6630f42a328d5c50003d988c971651e4662cb4791e5f6d35b026ef953f6"
HARDWARE_FIXTURE = {"gpu": "offline fixture", "memory_GiB": 95.0, "bf16_supported": True}


def test_constructor_is_inert(tmp_path):
    work = tmp_path / "not-created"
    original = list(sys.path)
    instance = ScientificWorkflow(PROFILE, work)
    assert instance.work_dir == work
    assert not work.exists()
    assert sys.path == original
    assert "v6_workflow" not in sys.modules


def test_exact_source_registry_and_repeatable_materialization(tmp_path):
    science = ScientificWorkflow(PROFILE, tmp_path / "work")
    first = science.prepare()
    assert science.prepare() == first
    config = json.loads((first / "config.json").read_text())
    assert len(config["source_hashes"]) == 80
    assert len(config["legacy_source_hashes"]) == 43
    assert set(config["setup_only_sources"]) == {
        "native_kernel_recovery.py",
        "v6_browser_setup.py",
        "v6_runtime_guard.py",
    }
    assert len(list((first / "source").glob("*.py"))) == 83
    for name, expected in {**config["source_hashes"], **config["setup_only_sources"]}.items():
        assert hashlib.sha256((first / "source" / name).read_bytes()).hexdigest() == expected
    assert len(config["original_source_hashes"]) == 80
    assert {
        name
        for name, value in config["source_hashes"].items()
        if config["original_source_hashes"][name] != value
    } == {"v6_agent_harness_payload.py", "v6_execution_compat.py"}


def test_readable_consumer_resources_materialize_exact_original_inventory(tmp_path):
    path = PROFILE / "source/v6_agent_harness_payload.py"
    module = runpy.run_path(str(path))
    source_tree = ast.parse(path.read_text())
    imports = {item.name for node in source_tree.body if isinstance(node, ast.Import) for item in node.names}
    assert not {"base64", "zlib"} & imports
    assert "PAYLOADS" not in module
    amendment = json.loads((PROFILE / "amendments/readable_consumer_assets_v1.json").read_text())
    result = module["materialize"](tmp_path / "consumer")
    assert result["inventory"] == amendment["consumer_files"]
    assert result["file_count"] == 20
    assert result["manifest_sha256"] == amendment["consumer_manifest_sha256"]
    assert len(result["files"]) == 21
    for name, record in amendment["consumer_files"].items():
        body = result["files"][name].read_bytes()
        assert body == module["payload_bytes"](name)
        assert len(body) == record["size"]
        assert hashlib.sha256(body).hexdigest() == record["sha256"]
    assert hashlib.sha256(module["manifest_bytes"]()).hexdigest() == amendment["consumer_manifest_sha256"]


def test_readable_consumer_transport_keeps_all_original_identity_registries():
    amendment = json.loads((PROFILE / "amendments/readable_consumer_assets_v1.json").read_text())
    module = ast.parse((PROFILE / "source/v6_execution_compat.py").read_text())
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    for name, expected in amendment["unchanged_identity_registry_sha256"].items():
        body = (json.dumps(constants[name], sort_keys=True, separators=(",", ":")) + "\n").encode()
        assert hashlib.sha256(body).hexdigest() == expected


@pytest.mark.parametrize("failure", ["changed", "extra"])
def test_readable_consumer_loader_rejects_modified_or_unexpected_resources(tmp_path, failure):
    source = PROFILE / "source"
    shutil.copyfile(source / "v6_agent_harness_payload.py", tmp_path / "v6_agent_harness_payload.py")
    shutil.copytree(source / "consumer_harness_v1", tmp_path / "consumer_harness_v1")
    module = runpy.run_path(str(tmp_path / "v6_agent_harness_payload.py"))
    if failure == "changed":
        target = tmp_path / "consumer_harness_v1/examples/island.txt"
        body = target.read_bytes()
        target.write_bytes(b"X" + body[1:])
    else:
        (tmp_path / "consumer_harness_v1/undeclared.py").write_text("raise RuntimeError('undeclared')")
    with pytest.raises(RuntimeError, match="differ|changed"):
        module["materialize"](tmp_path / "output")


def test_materialized_source_tampering_is_not_overwritten(tmp_path):
    science = ScientificWorkflow(PROFILE, tmp_path / "work")
    copied = science.prepare()
    target = copied / "source" / "v6_workflow.py"
    target.write_text("raise RuntimeError('changed')\n")
    with pytest.raises(IntegrityError, match="differs"):
        science.prepare()
    assert target.read_text() == "raise RuntimeError('changed')\n"


def test_actual_offline_resolvers_preserve_ranked_campaign(tmp_path):
    science = ScientificWorkflow(PROFILE, tmp_path / "work")
    original_path = list(sys.path)
    result = science.configure(hardware=HARDWARE_FIXTURE)
    assert result["status"] == "configured"
    assert result["configuration_verified"] is True
    assert result["workflow_started"] is False
    assert result["live_hardware_verified"] is False
    bundle = result["bundle"]
    assert bundle["config"]["campaign_hash"] == CAMPAIGN
    assert bundle["config"]["release_backend"] == "google_drive"
    assert len(bundle["config"]["source_hashes"]) == 80
    assert len(bundle["legacy_config"]["source_hashes"]) == 43
    transport = bundle["config"]["execution_provenance"]["consumer_harness_transport_amendment"]
    assert transport["consumer_output_bytes_unchanged"] is True
    assert transport["consumer_files_verified"] == 20
    assert transport["training_and_grading_policy_changed"] is False
    assert bundle["config"]["ranked_selection"]["training_count"] == 512
    assert sys.path == original_path
    assert "v6_workflow" not in sys.modules
    assert not list(science.work_dir.rglob("__pycache__"))


def test_run_requires_explicit_existing_setup_before_materialization(tmp_path):
    work = tmp_path / "work"
    science = ScientificWorkflow(PROFILE, work)
    with pytest.raises(RuntimeError, match="No training started"):
        science.run()
    with pytest.raises(RuntimeError, match="No training started"):
        science.run_phase("train")
    assert not work.exists()


def test_fixed_campaign_cannot_be_silently_restarted(tmp_path):
    science = ScientificWorkflow(PROFILE, tmp_path / "work")
    with pytest.raises(ValueError, match="continuation"):
        science.run(resume=False, setup_acknowledged=True)


def test_phase_name_is_data_not_a_command(tmp_path):
    science = ScientificWorkflow(PROFILE, tmp_path / "work")
    with pytest.raises(ValueError, match="phase"):
        science.run_phase("train; touch /tmp/unwanted", setup_acknowledged=True)
    assert not science.work_dir.exists()


def test_core_import_does_not_load_historical_gpu_or_auth_modules():
    code = (
        "import sys; from times_colab_helpers.scientific import ScientificWorkflow; "
        "assert not any(x in sys.modules for x in "
        "('torch', 'transformers', 'google.auth', 'v6_workflow', 'v5_stage_workflow'))"
    )
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="Frozen scientific worker cancellation uses Linux /proc")
def test_nested_independent_process_session_is_terminated(tmp_path):
    code = """
import os, runpy, subprocess, sys
driver = runpy.run_path(sys.argv[1])
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
try:
    assert os.getpgid(child.pid) != os.getpgid(os.getpid())
    assert child.pid in driver['_descendants']()
    driver['_terminate_descendants']()
    assert child.wait(timeout=3) != 0
finally:
    if child.poll() is None:
        child.kill()
        child.wait(timeout=3)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(PROFILE / "driver.py")],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
