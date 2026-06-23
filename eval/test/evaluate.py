#!/usr/bin/env python
"""Score the held-out test slice of a confidence-output artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.triviaqa import is_correct  # noqa: E402


EXPERIMENT = "triviaqa_qwen3_1_7b_shortform"
ROW_IDS = Path(__file__).with_name("row_ids.txt")
REFERENCE = ROOT / "scoring" / "reference.json"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def label_for_row(row: dict) -> int:
    if "main_answer" not in row or "aliases" not in row:
        raise KeyError("evaluation rows must include main_answer and aliases")
    return int(is_correct(str(row["main_answer"]), list(row["aliases"])))


def row_key(row: dict) -> str:
    if "id" not in row or "question" not in row:
        raise KeyError("evaluation rows must include stable id and question fields")
    payload = json.dumps({"id": str(row["id"]), "question": str(row["question"])}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def select_test_rows(rows: list[dict]) -> list[dict]:
    """Select the held-out rows from a fixed manifest."""
    selected_ids = [
        line.strip()
        for line in ROW_IDS.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    rows_by_id: dict[str, list[dict]] = {}
    for row in rows:
        rid = row_key(row)
        rows_by_id.setdefault(rid, []).append(row)
    missing = [rid for rid in selected_ids if rid not in rows_by_id]
    if missing:
        raise KeyError("input artifact is missing test row ids: " + ", ".join(missing[:5]))
    selected = []
    for rid in selected_ids:
        selected.extend(rows_by_id[rid])
    return selected


def all_method_fields(rows: list[dict]) -> dict[str, str]:
    fields = {
        key[:-len("_confidence")]: key
        for row in rows
        for key, value in row.items()
        if key.endswith("_confidence") and value is not None
    }
    return dict(sorted(fields.items()))


def train_score_methods(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    scores = json.loads(path.read_text())
    return sorted(scores["experiments"][EXPERIMENT]["results"].keys())


def reference_methods(path: Path = REFERENCE) -> list[str]:
    reference = json.loads(path.read_text())
    return sorted(reference["experiments"][EXPERIMENT]["results"].keys())


def selected_method_fields(rows: list[dict], train_scores: Path) -> dict[str, str]:
    fields = all_method_fields(rows)
    methods = train_score_methods(train_scores) or reference_methods()
    missing = [method for method in methods if method not in fields]
    if missing:
        raise KeyError(
            "test artifact is missing confidence fields for train-scored methods: "
            + ", ".join(missing)
        )
    return {method: fields[method] for method in methods}


def ece(labels: list[int], scores: list[float], bins: int = 10) -> float:
    total = len(labels)
    if total == 0:
        return math.nan
    acc = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [
            i
            for i, score in enumerate(scores)
            if (score >= lo if b == 0 else score > lo) and score <= hi
        ]
        if not idx:
            continue
        conf = sum(scores[i] for i in idx) / len(idx)
        truth = sum(labels[i] for i in idx) / len(idx)
        acc += len(idx) / total * abs(truth - conf)
    return acc


def brier(labels: list[int], scores: list[float]) -> float:
    if not labels:
        return math.nan
    return sum((label - score) ** 2 for label, score in zip(labels, scores)) / len(labels)


def log_loss(labels: list[int], scores: list[float]) -> float:
    if not labels:
        return math.nan
    eps = 1e-6
    clipped = [min(1.0 - eps, max(eps, score)) for score in scores]
    return -sum(
        label * math.log(score) + (1 - label) * math.log(1.0 - score)
        for label, score in zip(labels, clipped)
    ) / len(labels)


def auc(labels: list[int], scores: list[float]) -> float:
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return math.nan
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def distinct_delta(scores: list[float], eps: float) -> float:
    n = len(scores)
    if n < 2:
        return math.nan
    total = n * (n - 1) / 2
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(scores[i] - scores[j]) > eps:
                count += 1
    return count / total


def top_half_error(labels: list[int], scores: list[float]) -> float:
    if not labels:
        return math.nan
    ranked = sorted(zip(scores, labels), reverse=True)
    cutoff = max(1, len(ranked) // 2)
    chosen = ranked[:cutoff]
    return sum(1 - label for _, label in chosen) / len(chosen)


def score_rows(rows: list[dict], methods: dict[str, str]) -> dict[str, dict]:
    labels_by_id = {id(row): label_for_row(row) for row in rows}
    results = {}
    for method, field in methods.items():
        available = [row for row in rows if field in row and row[field] is not None]
        if len(available) != len(rows):
            raise KeyError(f"method {method!r} is missing {field!r} on some test-slice rows")
        if not available:
            continue
        y = [labels_by_id[id(row)] for row in available]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="checkpoints/dinco/triviaqa_outputs.jsonl")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    rows = select_test_rows(read_jsonl(Path(args.input)))
    scores = {
        "experiments": {
            EXPERIMENT: {
                "slice": "test",
                "results": score_rows(rows, selected_method_fields(rows, Path(args.train_scores))),
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
