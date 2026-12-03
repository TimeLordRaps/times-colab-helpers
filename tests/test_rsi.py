import json

import pytest

from times_colab_helpers.rsi import Candidate, Evaluation, RSIConfig, RSIExperiment


def make_experiment(tmp_path, scores, **config_options):
    calls = []
    held_out = [{"prompt": "held-out synthetic item"}]

    def generate(ctx):
        calls.append(("generate", ctx.iteration, ctx.incumbent))
        return ["generated synthetic item"]

    def judge(rows, ctx):
        assert rows == ["generated synthetic item"]
        return [(rows[0], 0.8)]

    def select(judged, ctx):
        return [row for row, score in judged if score > 0.5]

    def train(rows, ctx):
        assert rows == ["generated synthetic item"]
        return Candidate(f"candidate-{ctx.iteration}")

    def evaluate(model, supplied):
        assert supplied is held_out
        calls.append(("evaluate", model))
        score, passed = scores[model]
        return Evaluation(score, passed, 1)

    experiment = RSIExperiment(
        RSIConfig(tmp_path / "rsi", "synthetic-policy-v1", **config_options),
        generate=generate,
        judge=judge,
        select=select,
        train=train,
        evaluate=evaluate,
    )
    return experiment, held_out, calls


def test_improvement_gate_promotes_only_successful_candidates(tmp_path):
    experiment, data, calls = make_experiment(
        tmp_path,
        {
            "base": (0.5, True),
            "candidate-1": (0.8, True),
            "candidate-2": (0.9, False),
            "candidate-3": (0.7, True),
        },
    )
    result = experiment.run("base", data)
    assert result.status == "completed" and result.model == "candidate-1"
    assert [row["accepted"] for row in result.iterations] == [True, False, False]
    assert ("generate", 2, "candidate-1") in calls
    assert ("generate", 3, "candidate-1") in calls
    assert "held-out synthetic item" not in result.report_path.read_text()


def test_completed_resume_is_inert_and_rejects_changed_data_or_policy(tmp_path):
    experiment, data, calls = make_experiment(
        tmp_path, {"base": (0.5, True), "candidate-1": (0.7, True)}, max_iterations=1
    )
    first = experiment.run("base", data)
    before = len(calls)
    second = experiment.run("base", data, resume=True)
    assert len(calls) == before and second.model == first.model
    with pytest.raises(ValueError, match="changed"):
        experiment.run("base", [{"prompt": "different"}], resume=True)
    with pytest.raises(ValueError, match="resume=True"):
        experiment.run("base", data)


def test_unknown_baseline_does_not_start_generation(tmp_path):
    experiment, data, calls = make_experiment(tmp_path, {"base": (None, False)})
    result = experiment.run("base", data)
    assert result.status == "baseline_unverified"
    assert calls == [("evaluate", "base")]


def test_no_improvement_and_minimization(tmp_path):
    experiment, data, _ = make_experiment(
        tmp_path,
        {"base": (0.5, True), "candidate-1": (0.5, True), "candidate-2": (0.3, True)},
        max_iterations=2,
        maximize=False,
        min_improvement=0.1,
    )
    result = experiment.run("base", data)
    assert result.model == "candidate-2"
    assert [row["accepted"] for row in result.iterations] == [False, True]


def test_cost_bound_rejects_unevaluated_candidate(tmp_path):
    experiment, data, calls = make_experiment(tmp_path, {"base": (0.5, True)}, max_total_cost=1)
    experiment.train = lambda rows, ctx: Candidate("expensive", cost=1.1)
    result = experiment.run("base", data)
    assert result.status == "budget_exhausted" and result.model == "base"
    assert result.reported_cost == 1.1
    assert ("evaluate", "expensive") not in calls


def test_callback_failure_preserves_incumbent_and_is_not_replayed(tmp_path):
    experiment, data, calls = make_experiment(tmp_path, {"base": (0.5, True)})

    def broken(*_):
        raise RuntimeError("private provider payload")

    experiment.train = broken
    with pytest.raises(RuntimeError):
        experiment.run("base", data)
    report = experiment.config.output_dir / "rsi_report.json"
    contents = report.read_text()
    assert "private provider payload" not in contents
    state = json.loads(contents)
    assert state["current_model"] == "base" and state["status"] == "failed"
    before = len(calls)
    with pytest.raises(RuntimeError, match="not replayed"):
        experiment.run("base", data, resume=True)
    assert len(calls) == before


def test_candidate_reference_must_not_overwrite_incumbent(tmp_path):
    experiment, data, _ = make_experiment(tmp_path, {"base": (0.5, True)})
    experiment.train = lambda rows, ctx: Candidate(ctx.incumbent)
    with pytest.raises(ValueError, match="separate artifact"):
        experiment.run("base", data)


@pytest.mark.parametrize("score", [float("nan"), float("inf")])
def test_nonfinite_evaluation_is_not_success(score):
    with pytest.raises(ValueError, match="finite"):
        Evaluation(score, True, 1)


def test_empty_evaluation_cannot_pass():
    with pytest.raises(ValueError, match="measured evidence"):
        Evaluation(None, True, 0)


def test_candidate_cannot_improve_by_evaluating_fewer_held_out_rows(tmp_path):
    experiment, data, _ = make_experiment(tmp_path, {}, max_iterations=1)
    experiment.evaluate = lambda model, _: Evaluation(
        0.4 if model == "base" else 0.9, True, 10 if model == "base" else 1
    )
    assert experiment.run("base", data).model == "base"


def test_exact_cost_cap_can_accept_completed_evaluation(tmp_path):
    experiment, data, _ = make_experiment(tmp_path, {}, max_iterations=1, max_total_cost=1)
    experiment.train = lambda *_: Candidate("candidate", cost=0.5)
    experiment.evaluate = lambda model, _: Evaluation(
        0.4 if model == "base" else 0.9, True, 1, cost=0 if model == "base" else 0.5
    )
    result = experiment.run("base", data)
    assert result.model == "candidate" and result.reported_cost == 1
    assert result.status == "budget_exhausted"
