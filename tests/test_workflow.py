"""Actual filesystem recovery, dependency identity, and workflow-lock contracts."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest import mock

import pytest

from times_colab_helpers.workflow import ColabWorkflow


def artifact_valid(result):
    path = Path(result["path"])
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == result["sha256"]


def test_plan_has_no_writes_or_actions(tmp_path):
    root = tmp_path / "not-created"
    action = mock.Mock(return_value={})
    workflow = ColabWorkflow(root).add("prepare", action, revision="fixture-v1")
    assert workflow.plan() == [{"name": "prepare", "revision": "fixture-v1", "resumable": False}]
    action.assert_not_called()
    assert not root.exists()


def test_resume_rechecks_real_artifact_bytes(tmp_path):
    calls = []

    def action(context):
        calls.append(1)
        path = context.work_dir / "artifact.txt"
        path.write_text("verified synthetic output")
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    workflow = ColabWorkflow(tmp_path / "run").add(
        "produce", action, revision="fixture-v1", validate=artifact_valid
    )
    first = workflow.run_all()
    assert first.completed and first.reused == ()
    second = workflow.run_all()
    assert second.reused == ("produce",) and len(calls) == 1
    Path(first.results["produce"]["path"]).write_text("corrupt artifact")
    third = workflow.run_all()
    assert third.reused == () and len(calls) == 2
    assert artifact_valid(third.results["produce"])


def test_no_validator_means_no_automatic_reuse(tmp_path):
    action = mock.Mock(return_value={"value": 3})
    workflow = ColabWorkflow(tmp_path / "run").add("step", action, revision="v1")
    workflow.run_all()
    assert workflow.run_all().reused == ()
    assert action.call_count == 2


def test_tampered_cached_result_is_recomputed(tmp_path):
    action = mock.Mock(return_value={"value": 3})
    root = tmp_path / "run"
    workflow = ColabWorkflow(root).add("step", action, revision="v1", validate=lambda result: True)
    workflow.run_all()
    record = root / "steps/step.json"
    altered = json.loads(record.read_text())
    altered["result"]["value"] = 900
    record.write_text(json.dumps(altered))
    result = workflow.run_all()
    assert result.results["step"]["value"] == 3
    assert action.call_count == 2


def test_upstream_revision_and_result_invalidate_downstream(tmp_path):
    downstream = mock.Mock(side_effect=lambda context: {"seen": context.previous["upstream"]["value"]})

    def configured(revision, value):
        return (
            ColabWorkflow(tmp_path / "run")
            .add("upstream", lambda _: {"value": value}, revision=revision, validate=lambda result: True)
            .add("downstream", downstream, revision="v1", validate=lambda result: True)
        )

    assert configured("v1", 1).run_all().results["downstream"]["seen"] == 1
    assert configured("v1", 1).run_all().reused == ("upstream", "downstream")
    assert configured("v2", 1).run_all().reused == ()
    assert configured("v3", 2).run_all().results["downstream"]["seen"] == 2
    assert downstream.call_count == 3


def test_downstream_cannot_mutate_recorded_upstream_result(tmp_path):
    def mutate(context):
        context.previous["upstream"]["nested"]["value"] = 7
        return {"observed_local_copy": 7}

    workflow = (
        ColabWorkflow(tmp_path / "run")
        .add("upstream", lambda _: {"nested": {"value": 1}}, revision="v1")
        .add("downstream", mutate, revision="v1")
    )
    result = workflow.run_all()
    assert result.results["upstream"] == {"nested": {"value": 1}}
    stored = json.loads((tmp_path / "run/steps/upstream.json").read_text())
    assert stored["result"] == result.results["upstream"]


@pytest.mark.parametrize("exception,expected", [(RuntimeError, "failed"), (KeyboardInterrupt, "cancelled")])
def test_failure_and_cancellation_are_recorded_without_exception_content(tmp_path, exception, expected):
    secret = "synthetic-error-content-that-must-not-be-persisted"

    def fail(_):
        raise exception(secret)

    next_action = mock.Mock(return_value={})
    root = tmp_path / "run"
    workflow = (
        ColabWorkflow(root)
        .add("before", lambda _: {"ok": True}, revision="v1")
        .add("failure", fail, revision="v1")
        .add("after", next_action, revision="v1")
    )
    with pytest.raises(exception):
        workflow.run_all()
    report_text = (root / "workflow_report.json").read_text()
    report = json.loads(report_text)
    assert report["status"] == expected
    assert report["steps"]["failure"]["status"] == expected
    assert secret not in report_text
    assert not (root / "steps/failure.json").exists()
    next_action.assert_not_called()


def test_real_write_lock_prevents_overlapping_workflow(tmp_path):
    entered, release = Event(), Event()

    def action(_):
        entered.set()
        assert release.wait(5)
        return {"finished": True}

    root = tmp_path / "run"
    first = ColabWorkflow(root).add("step", action, revision="v1")
    second = ColabWorkflow(root).add("step", lambda _: {}, revision="v1")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(first.run_all)
        try:
            assert entered.wait(5)
            with pytest.raises(RuntimeError, match="Another workflow"):
                second.run_all()
        finally:
            release.set()
        assert future.result(timeout=5).completed


def test_truthy_non_boolean_validator_does_not_certify_success(tmp_path):
    workflow = ColabWorkflow(tmp_path / "run").add(
        "step", lambda _: {"value": 1}, revision="v1", validate=lambda _: 1
    )
    with pytest.raises(RuntimeError, match="validator"):
        workflow.run_all()
    assert json.loads((tmp_path / "run/workflow_report.json").read_text())["status"] == "failed"


def test_non_finite_result_cannot_be_marked_complete(tmp_path):
    workflow = ColabWorkflow(tmp_path / "run").add("step", lambda _: {"score": float("nan")}, revision="v1")
    with pytest.raises(ValueError):
        workflow.run_all()
    assert not (tmp_path / "run/steps/step.json").exists()
