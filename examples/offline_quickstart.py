"""Runnable package demonstration with synthetic judgments; no model or network.

Run: python examples/offline_quickstart.py --output ./demo-output
The deterministic fixture checks plumbing, not LM-as-judge quality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from times_colab_helpers import (
    Criterion,
    DatasetJudge,
    FunctionClient,
    LMJudge,
    Rubric,
    read_jsonl,
    split_dataset,
    top_k,
    write_jsonl,
)


def demonstration_model(messages):
    row = json.loads(messages[-1]["content"])
    score = 1 if row["answer"] == row["reference"] else 0
    return json.dumps(
        {"scores": {"matches_reference": {"score": score, "reason": "Synthetic exact-match fixture"}}}
    )


def main(output: Path) -> dict:
    rows = [
        {"id": "a", "prompt": "2+2", "answer": "4", "reference": "4"},
        {"id": "b", "prompt": "2+2", "answer": "5", "reference": "4"},
        {"id": "c", "prompt": "3+3", "answer": "6", "reference": "6"},
        {"id": "d", "prompt": "3+3", "answer": "8", "reference": "6"},
    ]
    training, held_out = split_dataset(rows, holdout_fraction=0.25, seed=10)
    judge = LMJudge(
        FunctionClient(demonstration_model, revision="synthetic-fixture-v1"),
        Rubric(
            (Criterion("matches_reference", "Matches the supplied reference", maximum=1),), revision="demo-v1"
        ),
    )
    observations = DatasetJudge(judge, workers=2).run(training, output_path=output / "judgments.jsonl")
    chosen = top_k(observations, 2, minimum_score=1.0)
    chosen_ids = {item.record_id for item in chosen}
    write_jsonl(output / "selected.jsonl", [row for row in training if row["id"] in chosen_ids])
    write_jsonl(output / "held_out.jsonl", held_out)
    assert len(read_jsonl(output / "held_out.jsonl")) == 1
    summary = {
        "synthetic_demo": True,
        "training_rows": len(training),
        "held_out_rows": len(held_out),
        "selected_ids": sorted(chosen_ids),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
