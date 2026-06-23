#!/usr/bin/env python
"""Evaluate method artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.triviaqa import is_correct
from metrics import auc, brier, distinct_delta, ece, log_loss, top_half_error


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "triviaqa_qwen3_1_7b_shortform"
REFERENCE = ROOT / "scoring" / "reference.json"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def reference_methods(path: Path = REFERENCE) -> list[str]:
    reference = json.loads(path.read_text())
    return sorted(reference["experiments"][EXPERIMENT]["results"].keys())


def method_fields(rows: list[dict], methods: list[str]) -> dict[str, str]:
    discovered = {
        key[: -len("_confidence")]: key
        for row in rows
        for key, value in row.items()
        if key.endswith("_confidence") and value is not None
    }
    missing = [method for method in methods if method not in discovered]
    if missing:
        raise KeyError(
            "input artifact is missing confidence fields for reference methods: "
            + ", ".join(missing)
        )
    return {method: discovered[method] for method in methods}


def score_rows(rows: list[dict], methods: dict[str, str]) -> dict:
    results = {}
    for method, field in methods.items():
        available = [row for row in rows if field in row and row[field] is not None]
        if len(available) != len(rows):
            raise KeyError(f"method {method!r} is missing {field!r} on some rows")
        if not available:
            continue
        y = [label_for_row(row) for row in available]
        scores = [min(1.0, max(0.0, float(row[field]))) for row in available]
        results[method] = {
            "ece": ece(y, scores),
            "brier": brier(y, scores),
            "log_loss": log_loss(y, scores),
            "auc": auc(y, scores),
            "top_half_error": top_half_error(y, scores),
            "delta0": distinct_delta(scores, 0.0),
            "delta001": distinct_delta(scores, 0.001),
            "accuracy": sum(y) / len(y) if y else None,
            "n": len(y),
        }
    return results


def label_for_row(row: dict) -> int:
    """Compute correctness from the artifact's answer and gold aliases.

    The evaluator deliberately ignores any method-supplied `correct` field so a
    future method cannot improve scores by writing its own labels.
    """
    if "main_answer" not in row or "aliases" not in row:
        raise KeyError("evaluation rows must include main_answer and aliases")
    return int(is_correct(str(row["main_answer"]), list(row["aliases"])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/dinco/triviaqa_outputs.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.input))
    scores = {
        "experiments": {
            EXPERIMENT: {
                "results": score_rows(rows, method_fields(rows, reference_methods())),
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
