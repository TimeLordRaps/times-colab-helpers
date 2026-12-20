"""Check a judge against reference labels before trusting what it scores.

Cohen's kappa, per-class precision and recall, a fail-closed gate, and a blind
label sheet for collecting human labels. Standard library only.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .exceptions import AgreementError


def cohen_kappa(
    reference: Sequence[Hashable], candidate: Sequence[Hashable], *, weights: str | None = None
) -> float:
    """Chance-corrected agreement between two raters.

    ``weights`` may be ``None``, ``"linear"`` or ``"quadratic"``; weighted forms
    treat the sorted labels as ordered. Returns ``nan`` when both raters used one
    and the same label throughout, because agreement is then untestable.
    """
    if len(reference) != len(candidate) or not reference:
        raise ValueError("need two equally long, non-empty label sequences")
    if weights not in (None, "linear", "quadratic"):
        raise ValueError("weights must be None, 'linear' or 'quadratic'")
    seen = set(reference) | set(candidate)
    try:
        labels = sorted(seen) if weights else list(seen)
    except TypeError as error:
        raise ValueError("weighted kappa needs labels that can be ordered") from error
    position = {label: index for index, label in enumerate(labels)}
    total = len(reference)

    def cost(i: int, j: int) -> float:
        if weights is None:
            return float(i != j)
        distance = abs(i - j) / max(1, len(labels) - 1)
        return distance if weights == "linear" else distance * distance

    observed = sum(cost(position[r], position[c]) for r, c in zip(reference, candidate)) / total
    rows = [0] * len(labels)
    columns = [0] * len(labels)
    for r, c in zip(reference, candidate):
        rows[position[r]] += 1
        columns[position[c]] += 1
    expected = sum(
        cost(i, j) * rows[i] * columns[j] for i in range(len(labels)) for j in range(len(labels))
    ) / (total * total)
    return 1 - observed / expected if expected else math.nan


@dataclass(frozen=True)
class AgreementReport:
    """Agreement overall and on the ``positive`` labels, the call usually reported."""

    n: int
    exact: float
    kappa: float
    positive_kappa: float
    reference_positive: int
    candidate_positive: int
    both_positive: int
    precision: float | None
    recall: float | None
    confusion: dict[Any, dict[Any, int]]


def agreement_report(
    reference: Sequence[Hashable], candidate: Sequence[Hashable], *, positive: Collection[Hashable]
) -> AgreementReport:
    """Compare ``candidate`` labels with ``reference`` labels, item by item.

    ``confusion[r][c]`` counts items the reference labelled ``r`` and the
    candidate labelled ``c``. ``precision`` or ``recall`` is ``None`` when there
    is nothing to divide by.
    """
    if isinstance(positive, str):
        positive = (positive,)
    kappa = cohen_kappa(reference, candidate)
    r_flags = [label in positive for label in reference]
    c_flags = [label in positive for label in candidate]
    both = sum(r and c for r, c in zip(r_flags, c_flags))
    confusion: dict[Any, dict[Any, int]] = {}
    for r, c in zip(reference, candidate):
        row = confusion.setdefault(r, {})
        row[c] = row.get(c, 0) + 1
    return AgreementReport(
        n=len(reference),
        exact=sum(r == c for r, c in zip(reference, candidate)) / len(reference),
        kappa=kappa,
        positive_kappa=cohen_kappa(r_flags, c_flags),
        reference_positive=sum(r_flags),
        candidate_positive=sum(c_flags),
        both_positive=both,
        precision=both / sum(c_flags) if any(c_flags) else None,
        recall=both / sum(r_flags) if any(r_flags) else None,
        confusion=confusion,
    )


def require_agreement(
    report: AgreementReport,
    *,
    min_positive_kappa: float | None = None,
    min_recall: float | None = None,
    min_precision: float | None = None,
    min_reference_positive: int = 10,
) -> AgreementReport:
    """Raise :class:`AgreementError` unless every requested threshold is met.

    A missing or undefined value fails. A gate that cannot be computed has not
    been passed. So does a reference with fewer than ``min_reference_positive``
    positive items, because a few matches say little about a judge.
    """
    thresholds = {
        "positive_kappa": min_positive_kappa,
        "recall": min_recall,
        "precision": min_precision,
    }
    if all(value is None for value in thresholds.values()):
        raise ValueError("set at least one threshold")
    if any(value is not None and not math.isfinite(value) for value in thresholds.values()):
        raise ValueError("thresholds must be finite numbers")
    failures = []
    if report.reference_positive < min_reference_positive:
        failures.append(f"reference positives {report.reference_positive} < {min_reference_positive}")
    for name, minimum in thresholds.items():
        if minimum is None:
            continue
        value = getattr(report, name)
        if value is None or math.isnan(value) or value < minimum:
            shown = "undefined" if value is None or math.isnan(value) else f"{value:.3f}"
            failures.append(f"{name} {shown} < {minimum}")
    if failures:
        raise AgreementError(f"judge agreement gate failed on {report.n} items: {'; '.join(failures)}")
    return report


def blind_label_sheet(
    records: Sequence[Mapping[str, Any]],
    sheet_path: str | Path,
    key_path: str | Path,
    *,
    text_field: str = "text",
    seed: int = 0,
) -> int:
    """Write shuffled texts for blind labelling and a separate key.

    The sheet holds only an id, the text and an empty ``label``; everything else
    about a record (which model wrote it, for example) goes into the key. Existing
    files are never overwritten, so labels already entered cannot be lost.
    """
    sheet, key = Path(sheet_path), Path(key_path)
    if sheet.exists() or key.exists():
        raise FileExistsError("refusing to overwrite an existing label sheet or key")
    order = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(order)
    width = max(4, len(str(len(records))))
    hidden: dict[str, dict[str, Any]] = {}
    lines = []
    for number, index in enumerate(order):
        record = records[index]
        identifier = f"item-{number:0{width}d}"
        hidden[identifier] = {k: v for k, v in record.items() if k != text_field}
        lines.append(json.dumps({"id": identifier, "text": record[text_field], "label": None}))
    sheet.parent.mkdir(parents=True, exist_ok=True)
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(hidden, indent=1), encoding="utf-8")
    sheet.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return len(lines)


def read_labels(
    sheet_path: str | Path, key_path: str | Path, *, allowed: Collection[Any], partial: bool = False
) -> list[tuple[dict[str, Any], Any]]:
    """Join a filled label sheet with its key as ``(record, label)`` pairs.

    Unlabelled rows are an error unless ``partial=True``; unknown labels and ids
    are always errors, as are repeated ids and, unless ``partial=True``, missing
    rows. Each record includes its ``id`` and ``text``.
    """
    hidden = json.loads(Path(key_path).read_text(encoding="utf-8"))
    pairs = []
    seen: set[str] = set()
    for line in Path(sheet_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] not in hidden:
            raise ValueError(f"unknown id in label sheet: {row['id']}")
        if row["id"] in seen:
            raise ValueError(f"id appears twice in label sheet: {row['id']}")
        seen.add(row["id"])
        if row.get("label") is None:
            if partial:
                continue
            raise ValueError(f"row {row['id']} has no label yet")
        if row["label"] not in allowed:
            raise ValueError(f"row {row['id']} has a label outside the allowed set")
        pairs.append(({"id": row["id"], "text": row["text"], **hidden[row["id"]]}, row["label"]))
    if not partial and len(seen) != len(hidden):
        raise ValueError(f"{len(hidden) - len(seen)} rows are missing from the label sheet")
    return pairs
