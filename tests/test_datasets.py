"""Stable held-out membership and durable JSONL writes with synthetic rows."""

import json

import pytest

from times_colab_helpers.datasets import dataset_fingerprint, read_jsonl, split_dataset, write_jsonl


def test_split_membership_is_stable_under_row_reordering():
    rows = [{"id": f"sample-{i}", "text": str(i)} for i in range(40)]
    first = split_dataset(rows, seed=17)
    second = split_dataset(list(reversed(rows)), seed=17)
    for original, reordered in zip(first, second, strict=True):
        assert {row["id"] for row in original} == {row["id"] for row in reordered}
    assert not ({r["id"] for r in first[0]} & {r["id"] for r in first[1]})
    assert len(first[0]) + len(first[1]) == len(rows)


def test_split_returns_copies_and_rejects_duplicate_ids():
    rows = [{"id": i, "nested": {"value": i}} for i in range(10)]
    train, heldout = split_dataset(rows, seed=0)
    train[0]["nested"]["value"] = "changed"
    assert all(isinstance(row["nested"]["value"], int) for row in rows)
    with pytest.raises(ValueError, match="Duplicate"):
        split_dataset([{"id": "same"}, {"id": "same"}])
    assert heldout


@pytest.mark.parametrize("identity", [None, True, "", [], {}])
def test_split_requires_valid_row_identity(identity):
    with pytest.raises(ValueError, match="identity"):
        split_dataset([{"id": identity}, {"id": "valid"}])


@pytest.mark.parametrize("fraction", [0, 1, True, float("nan"), float("inf")])
def test_split_rejects_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        split_dataset([{"id": 0}, {"id": 1}], holdout_fraction=fraction)


def test_jsonl_round_trip_is_unicode_safe(tmp_path):
    rows = [{"id": 1, "text": "時"}, {"id": 2, "text": "line\ninside"}]
    path = write_jsonl(tmp_path / "dataset.jsonl", rows)
    assert read_jsonl(path) == rows
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize("bad", ["{bad", "[1, 2]", '{"score": NaN}'])
def test_invalid_jsonl_is_rejected(tmp_path, bad):
    path = tmp_path / "dataset.jsonl"
    path.write_text('{"id": 0}\n' + bad + "\n")
    with pytest.raises(ValueError):
        read_jsonl(path)


def test_failed_jsonl_write_preserves_previous_dataset(tmp_path):
    path = write_jsonl(tmp_path / "dataset.jsonl", [{"id": "original"}])
    original = path.read_bytes()
    with pytest.raises(ValueError):
        write_jsonl(path, [{"id": "new"}, {"score": float("nan")}])
    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["dataset.jsonl"]


def test_fingerprint_tracks_content_and_row_order_but_not_key_order():
    first = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
    reordered_keys = [json.loads('{"text": "a", "id": 1}'), {"text": "b", "id": 2}]
    assert dataset_fingerprint(first) == dataset_fingerprint(reordered_keys)
    assert dataset_fingerprint(first) != dataset_fingerprint(reversed(first))
    assert dataset_fingerprint(first) != dataset_fingerprint([{**first[0], "text": "c"}, first[1]])
