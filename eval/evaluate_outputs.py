#!/usr/bin/env python
"""Evaluate method artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.triviaqa import is_correct
from metrics import auc, brier, distinct_delta, ece, log_loss, top_half_error


METHOD_FIELDS = {
    "vc": "vc_confidence",
    "sc": "sc_confidence",
    "nvc": "nvc_confidence",
    "dinco": "dinco_confidence",
    "nvc_no_nli": "nvc_no_nli_confidence",
    "dinco_no_nli": "dinco_no_nli_confidence",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_rows(rows: list[dict]) -> dict:
    results = {}
    for method, field in METHOD_FIELDS.items():
        available = [row for row in rows if field in row and row[field] is not None]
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


def filter_methods(results: dict, names: list[str]) -> dict:
    return {name: results[name] for name in names if name in results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/dinco/triviaqa_outputs.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    rows = read_jsonl(Path(args.input))
    all_results = score_rows(rows)
    scores = {
        "experiments": {
            "triviaqa_qwen3_1_7b_shortform": {
                "results": filter_methods(all_results, ["vc", "sc", "nvc", "dinco"]),
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
