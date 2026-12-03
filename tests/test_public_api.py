"""Public import boundaries and actual external-profile execution with synthetic files."""

import json
import os
import subprocess
import sys

import pytest

from times_colab_helpers import Profile, ScientificWorkflow
from times_colab_helpers.artifacts import build_manifest


def test_all_exports_remain_dependency_light():
    code = (
        "import sys,times_colab_helpers as t; "
        "[getattr(t,n) for n in t.__all__]; "
        "assert not any(n in sys.modules for n in ['torch','transformers','datasets','trl','mcp']); "
        "print(t.__version__)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "0.2.0"


def test_external_profile_materializes_and_reuses(tmp_path):
    root = tmp_path / "profile"
    (root / "source" / "module").mkdir(parents=True)
    (root / "source/module/main.py").write_text("VALUE = 42\n")
    manifest = {
        "schema": "times-colab-helpers.profile.v1",
        "name": "synthetic",
        "version": "1",
        "source_subdirectory": "source",
        "files": build_manifest(root / "source")["files"],
    }
    (root / "profile.json").write_text(json.dumps(manifest))
    profile = Profile.from_directory(root)
    destination = profile.materialize(tmp_path / "workspace")
    assert (destination / "module/main.py").read_text() == "VALUE = 42\n"
    assert profile.materialize(destination) == destination
    (destination / "module/main.py").write_text("VALUE = 99\n")
    with pytest.raises(Exception):
        profile.materialize(destination)


def test_actual_scientific_driver_is_caller_supplied(tmp_path):
    root = tmp_path / "driver"
    (root / "source").mkdir(parents=True)
    (root / "source/__init__.py").write_text("")
    (root / "config.json").write_text('{"example":true}')
    (root / "requirements-runtime.txt").write_text("")
    (root / "driver.py").write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "request=json.loads(Path(sys.argv[1]).read_text())\n"
        "result={'resume':request.get('resume'),'phase':request.get('phase'),'fixture':True}\n"
        "response={'ok':True,'operation':request['operation'],'result':result}\n"
        "Path(request['response']).write_text(json.dumps(response))\n"
    )
    manifest = build_manifest(root)
    manifest["schema"] = "times-colab-helpers.scientific-profile-manifest.v1"
    (root / "manifest.json").write_text(json.dumps(manifest))
    workflow = ScientificWorkflow(root, tmp_path / "run")
    assert workflow.configure()["fixture"] is True
    assert workflow.run(setup_acknowledged=True, resume=False)["resume"] is False
    assert workflow.run_phase("stage-2", setup_acknowledged=True)["phase"] == "stage-2"
    with pytest.raises(RuntimeError):
        workflow.run()


def test_cli_version_without_hardware_or_auth():
    result = subprocess.run(
        [sys.executable, "-m", "times_colab_helpers", "--version"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ},
    )
    assert result.stdout.strip() == "0.2.0"
