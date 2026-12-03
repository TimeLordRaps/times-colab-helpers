"""Controlled synthetic comparisons; no hosted model or GPU execution."""

import json
import threading
import time

import pytest

from times_colab_helpers.benchmarks import Benchmark
from times_colab_helpers.clients import FunctionClient
from times_colab_helpers.judging import Criterion, LMJudge, Rubric


def scored(value):
    return json.dumps({"scores": {"quality": {"score": value, "reason": "synthetic evidence"}}})


def make_judge(callback=None, revision="judge-fixture-1"):
    def score(messages):
        record = json.loads(messages[-1]["content"])
        return scored(float(record["response"]))

    return LMJudge(
        FunctionClient(callback or score, revision),
        Rubric((Criterion("quality", "Interpret this synthetic number as a score.", maximum=10),)),
    )


def model(value, revision="model-fixture-1"):
    return FunctionClient(lambda _: str(value), revision)


def rows():
    return [
        {"id": "a", "prompt": "prompt-a", "reference": "private row context"},
        {"id": "b", "prompt": "prompt-b"},
    ]


def test_full_comparison_has_exact_means_and_paired_deltas(tmp_path):
    result = Benchmark({"base": model(4), "trained": model(8, "trained-fixture-1")}, make_judge()).run(
        rows(), output_dir=tmp_path
    )
    report = result.report
    assert result.status == "completed"
    assert report["models"]["base"]["mean_score"] == 0.4
    assert report["models"]["trained"]["mean_score"] == 0.8
    pair = report["comparisons"][0]
    assert pair["comparable_records"] == 2 and pair["comparison_complete"]
    assert pair["mean_delta_second_minus_first"] == pytest.approx(0.4)
    assert report["winner_declared"] is False
    assert json.loads(result.report_path.read_text()) == report
    assert "private row context" not in (tmp_path / "generations.jsonl").read_text()


def test_paired_delta_uses_only_intersection_not_unpaired_means(tmp_path):
    def base(messages):
        return "2" if messages[-1]["content"] == "prompt-a" else "10"

    def trained(messages):
        if messages[-1]["content"] == "prompt-b":
            raise RuntimeError("unavailable")
        return "5"

    result = Benchmark(
        {"base": FunctionClient(base, "base"), "trained": FunctionClient(trained, "trained")}, make_judge()
    ).run(rows(), output_dir=tmp_path)
    assert result.status == "completed_with_incomplete_observations"
    assert result.report["models"]["base"]["mean_score"] == pytest.approx(0.6)
    assert result.report["models"]["trained"]["generation_failures"] == 1
    pair = result.report["comparisons"][0]
    assert pair["comparable_records"] == 1 and pair["missing_or_unscored_records"] == 1
    assert not pair["comparison_complete"]
    assert pair["mean_delta_second_minus_first"] == pytest.approx(0.3)
    assert pair["first_mean_on_comparable"] == 0.2


def test_judgment_failure_does_not_repeat_generations(tmp_path):
    generated = []
    judge_calls = []
    broken = [True]

    def generate(messages):
        generated.append(messages)
        return "7"

    def assess(messages):
        judge_calls.append(1)
        return "invalid" if broken[0] else scored(7)

    benchmark = Benchmark({"model": FunctionClient(generate, "generator")}, make_judge(assess))
    first = benchmark.run(rows(), output_dir=tmp_path)
    assert first.report["models"]["model"]["judgment_errors"] == 2
    assert len(generated) == len(judge_calls) == 2
    broken[0] = False
    second = benchmark.run(rows(), output_dir=tmp_path)
    assert second.report["models"]["model"]["scored"] == 2
    assert len(generated) == 2 and len(judge_calls) == 4
    benchmark.run(rows(), output_dir=tmp_path)
    assert len(generated) == 2 and len(judge_calls) == 4


def test_changed_judge_reuses_generations_but_changed_model_does_not(tmp_path):
    calls = []

    def generate(messages):
        calls.append(1)
        return "8"

    models = {"model": FunctionClient(generate, "model-one")}
    Benchmark(models, make_judge()).run(rows(), output_dir=tmp_path)
    Benchmark(models, make_judge(revision="judge-two")).run(rows(), output_dir=tmp_path)
    assert len(calls) == 2
    Benchmark({"model": FunctionClient(generate, "model-two")}, make_judge()).run(rows(), output_dir=tmp_path)
    assert len(calls) == 4
    changed_rows = [dict(rows()[0], reference="different"), rows()[1]]
    Benchmark(models, make_judge()).run(changed_rows, output_dir=tmp_path)
    assert len(calls) == 5


def test_missing_judgments_stay_unknown_without_zero_or_winner(tmp_path):
    def assess(messages):
        record = json.loads(messages[-1]["content"])
        return scored(None if record["response"] == "unknown" else 10)

    result = Benchmark(
        {"base": model(10), "trained": model("unknown", "unknown-model")}, make_judge(assess)
    ).run(rows(), output_dir=tmp_path)
    trained = result.report["models"]["trained"]
    assert trained["unknown"] == 2 and trained["mean_score"] is None
    assert trained["judgment_errors"] == trained["generation_failures"] == 0
    pair = result.report["comparisons"][0]
    assert pair["comparable_records"] == 0
    assert pair["mean_delta_second_minus_first"] is None
    assert not result.report["winner_declared"]


def test_generation_parallelism_is_bounded(tmp_path):
    lock = threading.Lock()
    active = peak = 0

    def generate(messages):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return "8"

    benchmark = Benchmark(
        {"one": FunctionClient(generate, "one"), "two": FunctionClient(generate, "two")},
        make_judge(),
        workers=3,
    )
    benchmark.run([{"id": str(i), "prompt": "test"} for i in range(5)], output_dir=tmp_path)
    assert 1 < peak <= 3


def test_generator_gets_only_prompt_and_judge_gets_reference_without_model_label(tmp_path):
    model_messages = []
    judge_records = []

    def generate(messages):
        model_messages.append(messages)
        return "8"

    def assess(messages):
        judge_records.append(json.loads(messages[-1]["content"]))
        return scored(8)

    benchmark = Benchmark(
        {"unusual-private-alias": FunctionClient(generate, "one")},
        make_judge(assess),
        system_prompt="same system prompt",
    )
    benchmark.run(
        [{"key": "a", "question": "question only", "reference": "reference answer"}],
        output_dir=tmp_path,
        id_key="key",
        prompt_key="question",
    )
    assert model_messages == [
        [{"role": "system", "content": "same system prompt"}, {"role": "user", "content": "question only"}]
    ]
    assert judge_records[0]["prompt"] == "question only"
    assert judge_records[0]["reference"] == "reference answer"
    assert "unusual-private-alias" not in json.dumps(judge_records)


def test_partial_generation_tail_recovers_and_modified_response_is_rejected(tmp_path):
    calls = []
    benchmark = Benchmark({"model": FunctionClient(lambda _: calls.append(1) or "8", "one")}, make_judge())
    benchmark.run(rows(), output_dir=tmp_path)
    journal = tmp_path / "generations.jsonl"
    good = journal.read_bytes()
    journal.write_bytes(good + b'{"unfinished":')
    benchmark.run(rows(), output_dir=tmp_path)
    assert len(calls) == 2 and journal.read_bytes() == good
    records = [json.loads(line) for line in good.splitlines()]
    records[0]["response"] = "1"
    damaged = "".join(json.dumps(record) + "\n" for record in records).encode()
    journal.write_bytes(damaged)
    with pytest.raises(ValueError, match="corrupt completed"):
        benchmark.run(rows(), output_dir=tmp_path)
    assert len(calls) == 2 and journal.read_bytes() == damaged


def test_frozen_judge_and_model_require_new_benchmark(tmp_path):
    judge = make_judge()
    benchmark = Benchmark({"model": model(8)}, judge)
    judge.rubric = Rubric((Criterion("different", "Changed scoring"),))
    with pytest.raises(ValueError, match="Judge or rubric changed"):
        benchmark.run(rows(), output_dir=tmp_path)
    benchmark = Benchmark({"model": model(8)}, make_judge())
    benchmark.models["model"] = model(7, "new")
    with pytest.raises(ValueError, match="Model identities changed"):
        benchmark.run(rows(), output_dir=tmp_path)


def test_generation_exception_values_are_not_persisted(tmp_path, monkeypatch):
    monkeypatch.setenv("FIXTURE_API_KEY", "private-fixture-secret")

    def fail(messages):
        raise RuntimeError("private-fixture-secret and raw private prompt")

    result = Benchmark({"model": FunctionClient(fail, "failed")}, make_judge()).run(
        rows(), output_dir=tmp_path
    )
    assert result.report["models"]["model"]["generation_failures"] == 2
    journal = (tmp_path / "generations.jsonl").read_text()
    assert "private-fixture-secret" not in journal and "raw private prompt" not in journal


def test_model_specific_render_preparation_reaches_visual_judge(tmp_path):
    records = []
    images = []

    def visual_assess(messages):
        content = messages[-1]["content"]
        records.append(json.loads(content[0]["text"]))
        images.append(content[1]["image_url"]["url"])
        return scored(8)

    visual = LMJudge(
        FunctionClient(visual_assess, "visual-judge"), make_judge().rubric, image_field="renders"
    )

    def prepare(name, row, response):
        return {
            "renders": [f"https://images.example.invalid/{name}/{row['id']}.png"],
            "render_revision": "fixture-render-v1",
        }

    result = Benchmark(
        {"base": model(4), "trained": model(8, "trained")},
        visual,
        prepare_record=prepare,
        preparation_revision="renderer-v1",
    ).run(rows(), output_dir=tmp_path)
    assert result.status == "completed"
    assert sorted(images) == sorted(
        f"https://images.example.invalid/{name}/{record_id}.png"
        for name in ("base", "trained")
        for record_id in ("a", "b")
    )
    assert all(record["_benchmark_preparation_revision"] == "renderer-v1" for record in records)
    assert {record["response"] for record in records} == {"4", "8"}


def test_preparation_failure_preserves_generation_cache_and_revision_invalidates_judgments(tmp_path):
    generations = []
    judgments = []
    broken = [True]

    def generate(messages):
        generations.append(1)
        return "8"

    def prepare(name, row, response):
        if broken[0]:
            raise RuntimeError("private renderer details")
        return {"renderer_evidence": "fixture"}

    models = {"model": FunctionClient(generate, "generator")}
    assessor = make_judge(lambda messages: judgments.append(1) or scored(8))
    benchmark = Benchmark(models, assessor, prepare_record=prepare, preparation_revision="renderer-v1")
    first = benchmark.run(rows(), output_dir=tmp_path)
    assert first.report["models"]["model"]["preparation_failures"] == 2
    assert first.report["models"]["model"]["generated"] == 2
    assert first.report["models"]["model"]["generation_failures"] == 0
    assert len(generations) == 2 and not judgments
    assert "private renderer details" not in first.report_path.read_text()
    broken[0] = False
    second = benchmark.run(rows(), output_dir=tmp_path)
    assert second.status == "completed" and len(generations) == len(judgments) == 2
    benchmark.run(rows(), output_dir=tmp_path)
    assert len(generations) == len(judgments) == 2
    changed = Benchmark(models, assessor, prepare_record=prepare, preparation_revision="renderer-v2").run(
        rows(), output_dir=tmp_path
    )
    assert len(generations) == 2 and len(judgments) == 4
    assert changed.report["identity"] != second.report["identity"]


def test_preparation_needs_revision_and_cannot_change_comparison_prompt(tmp_path):
    with pytest.raises(ValueError, match="preparation_revision"):
        Benchmark({"model": model(8)}, make_judge(), prepare_record=lambda *args: {})
    benchmark = Benchmark(
        {"model": model(8)},
        make_judge(),
        prepare_record=lambda *args: {"prompt": "different task"},
        preparation_revision="fixture",
    )
    result = benchmark.run(rows(), output_dir=tmp_path)
    assert result.report["models"]["model"]["preparation_failures"] == 2
    assert result.report["models"]["model"]["scored"] == 0


@pytest.mark.parametrize(
    "bad_rows",
    [
        [],
        [{"id": "a"}],
        [{"id": "a", "prompt": ""}],
        [{"id": "a", "prompt": "x"}, {"id": "a", "prompt": "y"}],
    ],
)
def test_invalid_dataset_fails_before_generating(tmp_path, bad_rows):
    calls = []
    benchmark = Benchmark({"model": FunctionClient(lambda _: calls.append(1) or "8", "one")}, make_judge())
    with pytest.raises(ValueError):
        benchmark.run(bad_rows, output_dir=tmp_path / "not-created")
    assert not calls and not (tmp_path / "not-created").exists()
