"""Intervals, judge agreement and blind label sheets, checked against hand-computed values."""

import json
import math

import pytest

from times_colab_helpers import (
    agreement_report,
    blind_label_sheet,
    bootstrap_interval,
    cohen_kappa,
    difference_interval,
    read_labels,
    require_agreement,
    wilson_interval,
)
from times_colab_helpers.exceptions import AgreementError


def test_wilson_matches_the_closed_form_and_keeps_an_upper_bound_at_zero():
    half = wilson_interval(50, 100)
    assert half.estimate == 0.5
    assert half.low == pytest.approx(0.403832, abs=1e-5)
    assert half.high == pytest.approx(0.596168, abs=1e-5)
    none = wilson_interval(0, 1100)
    assert none.low == 0.0
    assert none.high == pytest.approx(0.003480, abs=1e-5)
    assert wilson_interval(7, 7).high == 1.0
    with pytest.raises(ValueError):
        wilson_interval(2, 1)


def test_bootstrap_is_reproducible_and_widens_when_samples_are_clustered():
    values = [1.0] * 20 + [0.0] * 20
    groups = [index // 10 for index in range(40)]
    plain = bootstrap_interval(values, seed=3)
    assert plain == bootstrap_interval(values, seed=3)
    assert plain.low <= plain.estimate == 0.5 <= plain.high
    clustered = bootstrap_interval(values, groups=groups, seed=3)
    assert clustered.high - clustered.low > plain.high - plain.low
    with pytest.raises(ValueError):
        bootstrap_interval(values, groups=groups[:-1])


def test_paired_difference_cancels_shared_noise():
    first = [float(i % 2) + 0.25 for i in range(30)]
    second = [float(i % 2) for i in range(30)]
    paired = difference_interval(first, second, paired=True)
    assert paired.low == pytest.approx(0.25) and paired.high == pytest.approx(0.25)
    unpaired = difference_interval(first, second)
    assert unpaired.low < 0.25 < unpaired.high
    with pytest.raises(ValueError):
        difference_interval(first, second[:-1], paired=True)


def test_kappa_from_a_known_confusion_table():
    # [[31, 29], [4, 156]]: observed 187/220, expected (60*35 + 160*185) / 220**2
    reference = [1] * 60 + [0] * 160
    candidate = [1] * 31 + [0] * 29 + [1] * 4 + [0] * 156
    observed, expected = 187 / 220, (60 * 35 + 160 * 185) / 220**2
    assert cohen_kappa(reference, candidate) == pytest.approx((observed - expected) / (1 - expected))
    assert cohen_kappa(reference, reference) == 1.0
    assert math.isnan(cohen_kappa([0, 0], [0, 0]))


def test_weighted_kappa_penalises_distant_disagreement_more():
    reference = [0, 0, 1, 1, 2, 2]
    near = [0, 1, 1, 1, 2, 2]
    far = [0, 2, 1, 1, 2, 2]
    assert cohen_kappa(reference, near, weights="linear") == pytest.approx(0.8)
    assert cohen_kappa(reference, near, weights="quadratic") == pytest.approx(6 / 7)
    assert cohen_kappa(reference, near, weights="quadratic") > cohen_kappa(
        reference, far, weights="quadratic"
    )
    with pytest.raises(ValueError, match="ordered"):
        cohen_kappa([0, None], [0, 1], weights="linear")


def test_gate_fails_on_low_recall_even_when_kappa_passes():
    reference = [2] * 60 + [0] * 160
    candidate = [2] * 31 + [0] * 29 + [2] * 4 + [0] * 156
    report = agreement_report(reference, candidate, positive={2})
    assert (report.reference_positive, report.candidate_positive, report.both_positive) == (60, 35, 31)
    assert report.recall == pytest.approx(31 / 60)
    assert report.confusion[2] == {2: 31, 0: 29}
    require_agreement(report, min_positive_kappa=0.5)
    with pytest.raises(AgreementError, match="recall"):
        require_agreement(report, min_positive_kappa=0.5, min_recall=0.8)
    with pytest.raises(ValueError):
        require_agreement(report)


def test_gate_fails_closed_when_a_value_is_undefined():
    report = agreement_report([0, 0, 0], [0, 0, 0], positive={2})
    assert report.recall is None
    with pytest.raises(AgreementError, match="undefined"):
        require_agreement(report, min_positive_kappa=0.1)


def test_blind_sheet_hides_the_source_and_never_overwrites(tmp_path):
    records = [{"text": f"passage {i}", "model": "filtered" if i % 2 else "unfiltered"} for i in range(12)]
    sheet, key = tmp_path / "sheet.jsonl", tmp_path / "keys/key.json"
    assert blind_label_sheet(records, sheet, key, seed=1) == 12
    rows = [json.loads(line) for line in sheet.read_text(encoding="utf-8").splitlines()]
    assert "filtered" not in sheet.read_text(encoding="utf-8")
    assert [row["text"] for row in rows] != [record["text"] for record in records]
    with pytest.raises(FileExistsError):
        blind_label_sheet(records, sheet, key)
    with pytest.raises(ValueError, match="no label"):
        read_labels(sheet, key, allowed={0, 1, 2})
    for row in rows:
        row["label"] = 0
    sheet.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    pairs = read_labels(sheet, key, allowed={0, 1, 2})
    assert len(pairs) == 12
    by_text = {record["text"]: record["model"] for record in records}
    assert all(by_text[record["text"]] == record["model"] for record, _ in pairs)
    with pytest.raises(ValueError, match="allowed"):
        read_labels(sheet, key, allowed={1})


def test_gate_rejects_nan_thresholds_and_tiny_references():
    missed = agreement_report([2] * 20 + [0] * 20, [0] * 40, positive={2})
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="finite"):
            require_agreement(missed, min_recall=bad)
    tiny = agreement_report([2, 2, 2] + [0] * 7, [2, 2, 2] + [0] * 7, positive={2})
    with pytest.raises(AgreementError, match="reference positives 3 < 10"):
        require_agreement(tiny, min_recall=0.8)
    require_agreement(tiny, min_recall=0.8, min_reference_positive=3)


def test_read_labels_rejects_repeated_and_missing_rows(tmp_path):
    sheet, key = tmp_path / "sheet.jsonl", tmp_path / "key.json"
    blind_label_sheet([{"text": f"passage {i}"} for i in range(4)], sheet, key)
    lines = [json.dumps({**json.loads(line), "label": 0}) for line in sheet.read_text().splitlines()]
    sheet.write_text("\n".join([*lines, lines[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        read_labels(sheet, key, allowed={0})
    sheet.write_text("\n".join(lines[:3]), encoding="utf-8")
    with pytest.raises(ValueError, match="1 rows are missing"):
        read_labels(sheet, key, allowed={0})
    assert len(read_labels(sheet, key, allowed={0}, partial=True)) == 3
