"""Synthetic judges verify orchestration; these are not model-quality measurements."""

import json
import threading
import time
from dataclasses import replace

import pytest

from times_colab_helpers.clients import FunctionClient
from times_colab_helpers.judging import (
    Criterion,
    DatasetJudge,
    Judgment,
    LMJudge,
    Rubric,
    rank_results,
    top_k,
)


def output(value, reason="fixture evidence"):
    return json.dumps({"scores": {"quality": {"score": value, "reason": reason}}})


def rubric(**kwargs):
    return Rubric((Criterion("quality", "Score correctness from 0 to 10.", maximum=10),), **kwargs)


def judge(function=None, *, revision="fixture-1", rubric_value=None):
    return LMJudge(
        FunctionClient(function or (lambda _: output(8)), revision),
        rubric_value or rubric(),
    )


def test_weighted_normalization_and_unknown_masking():
    r = Rubric((Criterion("a", "first", -1, 1, 1), Criterion("b", "second", 0, 10, 3)))
    c = FunctionClient(
        lambda _: json.dumps(
            {
                "scores": {
                    "a": {"score": 0, "reason": "a"},
                    "b": {"score": 10, "reason": "b"},
                }
            }
        ),
        "fixture",
    )
    result = LMJudge(c, r).judge({"input": "x"})
    assert result.status == "scored"
    assert result.score == pytest.approx(0.875)
    missing = judge(lambda _: output(None)).judge({"input": "x"})
    assert missing.status == "unknown" and missing.score is None
    assert missing.criteria == {"quality": None}


@pytest.mark.parametrize(
    "bad",
    [
        output(11),
        output(True),
        output(float("nan")),
        "not-json",
        '{"scores":{}}',
        '{"scores":{"quality":{"score":8}}}',
    ],
)
def test_invalid_judgment_is_an_error_not_zero(bad):
    result = judge(lambda _: bad).judge({"id": "x"})
    assert result.status == "error" and result.score is None
    assert result.error and bad not in result.error


def test_environment_secrets_are_redacted_from_criterion_reasons(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "private-fixture-value")
    result = judge(lambda _: output(8, "echo private-fixture-value")).judge({"id": "a"})
    assert result.reasons["quality"] == "echo [REDACTED]"


def test_parallel_execution_and_return_order(tmp_path):
    lock = threading.Lock()
    active = peak = 0

    def model(messages):
        nonlocal active, peak
        data = json.loads(messages[-1]["content"])
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.005 * (8 - data["value"]))
        with lock:
            active -= 1
        return output(data["value"])

    rows = [{"id": str(i), "value": i} for i in range(8)]
    path = tmp_path / "judgments.jsonl"
    result = DatasetJudge(judge(model), workers=4).run(rows, output_path=path)
    assert [r.record_id for r in result] == [str(i) for i in range(8)]
    assert 1 < peak <= 4
    assert len(path.read_text().splitlines()) == 8
    assert "value" not in path.read_text()
    assert not path.with_name(path.name + ".lock").exists()


def test_resume_is_exact_for_content_rubric_and_model_revision(tmp_path):
    calls = []

    def model(messages):
        calls.append(1)
        return output(7)

    path = tmp_path / "observations.jsonl"
    rows = [{"id": "a", "response": "first"}, {"id": "b", "response": "second"}]
    evaluator = DatasetJudge(judge(model), workers=2)
    first = evaluator.run(rows, output_path=path)
    assert len(calls) == 2
    progress = []
    assert evaluator.run(rows, output_path=path, progress=lambda r, reused: progress.append(reused)) == first
    assert len(calls) == 2 and progress == [True, True]
    changed = [dict(rows[0], response="changed"), rows[1]]
    evaluator.run(changed, output_path=path)
    assert len(calls) == 3
    DatasetJudge(judge(model, revision="fixture-2")).run(rows, output_path=path)
    assert len(calls) == 5
    DatasetJudge(judge(model, rubric_value=rubric(revision="2"))).run(rows, output_path=path)
    assert len(calls) == 7


def test_unknown_reuse_is_explicit_and_errors_retry(tmp_path):
    calls = []

    def model(messages):
        calls.append(1)
        data = json.loads(messages[-1]["content"])
        return output(None) if data["id"] == "unknown" else "invalid"

    evaluator = DatasetJudge(judge(model))
    rows = [{"id": "unknown"}, {"id": "error"}]
    path = tmp_path / "observations.jsonl"
    result = evaluator.run(rows, output_path=path)
    assert [r.status for r in result] == ["unknown", "error"]
    evaluator.run(rows, output_path=path)
    assert len(calls) == 3
    evaluator.run(rows, output_path=path, retry_unknown=True)
    assert len(calls) == 5


def test_partial_final_append_recovers_but_completed_corruption_is_preserved(tmp_path):
    evaluator = DatasetJudge(judge())
    path = tmp_path / "observations.jsonl"
    result = evaluator.run([{"id": "a"}], output_path=path)
    good = path.read_bytes()
    path.write_bytes(good + b'{"partial":')
    assert evaluator.run([{"id": "a"}], output_path=path) == result
    assert path.read_bytes() == good
    corrupt = good + b'{"bad":}\n'
    path.write_bytes(corrupt)
    with pytest.raises(ValueError, match="malformed completed"):
        evaluator.run([{"id": "a"}], output_path=path)
    assert path.read_bytes() == corrupt


def test_journal_lock_prevents_concurrent_writer(tmp_path):
    path = tmp_path / "observations.jsonl"
    lock = path.with_name(path.name + ".lock")
    lock.write_text("existing writer")
    with pytest.raises(RuntimeError, match="locked"):
        DatasetJudge(judge()).run([{"id": "a"}], output_path=path)
    assert lock.read_text() == "existing writer"
    assert not path.exists()


def test_no_resume_does_not_destroy_prior_results(tmp_path):
    path = tmp_path / "observations.jsonl"
    evaluator = DatasetJudge(judge())
    evaluator.run([{"id": "a"}], output_path=path)
    previous = path.read_bytes()
    with pytest.raises(FileExistsError):
        evaluator.run([{"id": "b"}], output_path=path, resume=False)
    assert path.read_bytes() == previous


def test_cached_aggregate_must_match_components(tmp_path):
    path = tmp_path / "observations.jsonl"
    evaluator = DatasetJudge(judge())
    result = evaluator.run([{"id": "a"}], output_path=path)
    corrupt = result[0].to_dict()
    corrupt["score"] = 0.1
    path.write_text(json.dumps(corrupt) + "\n")
    with pytest.raises(ValueError, match="aggregate"):
        evaluator.run([{"id": "a"}], output_path=path)


def test_unique_ids_and_explicit_columns():
    evaluator = DatasetJudge(judge())
    with pytest.raises(ValueError, match="unique"):
        evaluator.run([{"id": "a"}, {"id": "a"}])
    with pytest.raises(ValueError, match="id_key"):
        evaluator.run([{"text": "no id"}])
    assert evaluator.run([{"key": 5}], id_key="key")[0].record_id == "5"


def test_ranking_excludes_unknown_and_errors_and_breaks_ties():
    evaluator = judge()
    a = evaluator.judge({"id": "a"}, record_id="a")
    b = evaluator.judge({"id": "b"}, record_id="b")
    unknown = replace(a, record_id="u", status="unknown", score=None, criteria={"quality": None})
    failed = replace(
        a,
        record_id="f",
        status="error",
        score=None,
        criteria={},
        reasons={},
        error="failure",
    )
    assert [r.record_id for r in rank_results([b, unknown, a, failed])] == ["a", "b"]
    assert top_k([b, unknown, a, failed], 1) == [a]
    assert top_k([a, b], 10, minimum_score=0.9) == []
    assert len(top_k([a, unknown], 512)) == 1
    with pytest.raises(ValueError, match="one exact judge"):
        rank_results([a, replace(b, judge_identity="another")])


def test_pairwise_swaps_order_and_preserves_disagreement():
    calls = []

    def compare(messages):
        data = json.loads(messages[-1]["content"])
        calls.append(data)
        return json.dumps({"winner": "A" if data["A"]["value"] > data["B"]["value"] else "B"})

    result = judge(compare).compare({"value": 5}, {"value": 2})
    assert result.winner == "left" and result.consistent
    assert len(calls) == 2 and calls[0]["A"] == calls[1]["B"]
    biased = judge(lambda _: '{"winner":"A"}').compare({"value": 5}, {"value": 2})
    assert biased.winner == "unknown" and not biased.consistent


def test_visual_judging_attaches_actual_image_blocks():
    calls = []
    client = FunctionClient(lambda messages: calls.append(messages) or output(8), "visual-fixture")
    visual = LMJudge(client, rubric(), image_field="renders")
    row = {
        "id": "a",
        "renders": ["https://images.example.invalid/front.png", "http://localhost:9000/side.png"],
        "objects": ["cube", "sphere"],
    }
    result = visual.judge(row)
    assert result.status == "scored"
    content = calls[0][-1]["content"]
    assert content[0] == {"type": "text", "text": json.dumps(row, sort_keys=True, separators=(",", ":"))}
    assert content[1:] == [{"type": "image_url", "image_url": {"url": url}} for url in row["renders"]]


@pytest.mark.parametrize(
    "images",
    [
        [],
        "https://images.example.invalid/x.png",
        ["data:image/png;base64,fixture"],
        ["file:///private/render.png"],
        ["ftp://example.invalid/image.png"],
        ["https://user:password@example.invalid/v1"],
    ],
    ids=["empty", "not-a-list", "encoded-data", "local-file", "non-http", "embedded-credentials"],
)
def test_visual_judging_rejects_invalid_urls_without_calling_model(images):
    calls = []
    client = FunctionClient(lambda messages: calls.append(messages) or output(8), "visual-fixture")
    result = LMJudge(client, rubric(), image_field="renders").judge({"id": "a", "renders": images})
    assert result.status == "error" and result.score is None
    assert not calls


def test_image_field_changes_resume_identity_and_visual_pairwise_is_explicit(tmp_path):
    calls = []
    client = FunctionClient(lambda messages: calls.append(messages) or output(8), "visual-fixture")
    first = LMJudge(client, rubric(), image_field="front")
    second = LMJudge(client, rubric(), image_field="side")
    row = {
        "id": "a",
        "front": ["https://images.example.invalid/a.png"],
        "side": ["https://images.example.invalid/b.png"],
        "image_revision": "fixture-render-v1",
    }
    path = tmp_path / "visual.jsonl"
    DatasetJudge(first).run([row], output_path=path)
    DatasetJudge(second).run([row], output_path=path)
    assert len(calls) == 2 and first.identity != second.identity
    with pytest.raises(ValueError, match="Visual pairwise"):
        first.compare(row, row)
    assert len(calls) == 2


def test_json_judgment_round_trip():
    result = judge().judge({"id": "a"})
    assert Judgment.from_dict(result.to_dict()) == result
    with pytest.raises(ValueError):
        Judgment.from_dict({**result.to_dict(), "score": float("nan")})


@pytest.mark.parametrize(
    "kwargs",
    [{"maximum": 0}, {"weight": 0}, {"weight": float("inf")}, {"minimum": True}],
)
def test_invalid_rubric_bounds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Criterion("quality", "instructions", **kwargs)
