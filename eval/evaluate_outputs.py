#!/usr/bin/env python
"""Evaluate method artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metrics import auc, brier, distinct_delta, ece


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
    labels = [int(row["correct"]) for row in rows]
    results = {}
    for method, field in METHOD_FIELDS.items():
        available = [row for row in rows if field in row and row[field] is not None]
        if not available:
            continue
        y = [int(row["correct"]) for row in available]
        scores = [min(1.0, max(0.0, float(row[field]))) for row in available]
        results[method] = {
            "ece": ece(y, scores),
            "brier": brier(y, scores),
            "auc": auc(y, scores),
            "delta0": distinct_delta(scores, 0.0),
            "delta001": distinct_delta(scores, 0.001),
            "accuracy": sum(y) / len(y) if y else None,
            "n": len(y),
        }
    return results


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
            },
            "triviaqa_qwen3_1_7b_nli_ablation": {
                "results": filter_methods(all_results, ["nvc", "nvc_no_nli", "dinco", "dinco_no_nli"]),
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
