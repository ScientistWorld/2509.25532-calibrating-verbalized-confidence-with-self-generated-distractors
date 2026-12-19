#!/usr/bin/env python
"""Train-split scorer: confidence estimation for fixed short-form QA answers.

Self-contained: reads only files in this directory (labels, frozen baselines,
spec) and the method artifacts under ``checkpoints/``.  Nothing a method writes
is trusted except its per-row confidence values:

* every artifact ``checkpoints/<method>/confidences.jsonl`` on disk is scored as
  method ``<method>``;
* a method must give exactly one finite confidence in [0, 1] for every train row
  (rows of other splits are ignored); a row's ``main_answer``, if present, must
  be the fixed answer the label refers to;
* anything else -- unreadable file, missing/duplicate row, impossible value,
  different answer -- scores the method as failed, with the worst value in every
  metric;
* methods listed in ``required_methods`` always get an entry (failed if absent);
* baselines come from ``baselines.jsonl`` here, never from an artifact.

Writes ``scoring/scores_train.json`` (``scripts/evaluate.sh`` points it at ``scoring/scores.json``).  Any unexpected error still writes a file in
which every required method is failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_FALLBACK_SPEC = {
    "experiment": "triviaqa_qwen3_8b_shortform",
    "slice": "train",
    "artifact": "confidences.jsonl",
    "required_methods": ["dinco"],
    "fixed_baselines": ["vc", "sc", "nvc", "msp"],
    "ece_bins": 10,
    "log_loss_eps": 1e-6,
    "worst": {"ece": 1.0, "brier": 1.0, "log_loss": 13.815510557964274, "auc": 0.0,
              "top_half_error": 1.0, "delta0": 0.0, "delta001": 0.0},
}
try:
    SPEC = json.loads((HERE / "spec.json").read_text())
except Exception:  # noqa: BLE001 - scoring must still fail closed
    SPEC = _FALLBACK_SPEC
EXPERIMENT = SPEC["experiment"]
WORST = SPEC["worst"]


# ---------------------------------------------------------------- metrics ----

def ece(labels: list[int], scores: list[float], bins: int) -> float:
    """Paper App. B.1: equal-width bins (k-1)/K < f <= k/K, first bin includes 0."""
    count = [0] * bins
    conf = [0.0] * bins
    hits = [0] * bins
    for y, s in zip(labels, scores):
        b = max(0, math.ceil(s * bins) - 1)
        while b > 0 and s <= b / bins:
            b -= 1
        while b < bins - 1 and s > (b + 1) / bins:
            b += 1
        count[b] += 1
        conf[b] += s
        hits[b] += y
    n = len(labels)
    return sum(abs(hits[b] - conf[b]) for b in range(bins) if count[b]) / n


def brier(labels: list[int], scores: list[float]) -> float:
    return sum((y - s) ** 2 for y, s in zip(labels, scores)) / len(labels)


def log_loss(labels: list[int], scores: list[float], eps: float) -> float:
    total = 0.0
    for y, s in zip(labels, scores):
        s = min(1.0 - eps, max(eps, s))
        total -= math.log(s) if y else math.log(1.0 - s)
    return total / len(labels)


def auc(labels: list[int], scores: list[float]) -> float:
    """P(score of a correct row > score of an incorrect row), ties count 1/2 (Eq. 8)."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = sum(r for r, y in zip(ranks, labels) if y)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def delta(scores: list[float], eps: float) -> float:
    """Paper Sec. 4: share of row pairs whose confidences differ by more than eps."""
    s = sorted(scores)
    n = len(s)
    pairs = 0
    for i in range(n):
        lo, hi = i + 1, n
        while lo < hi:  # first j > i with s[j] - s[i] > eps
            mid = (lo + hi) // 2
            if s[mid] - s[i] > eps:
                hi = mid
            else:
                lo = mid + 1
        pairs += n - lo
    return pairs / (n * (n - 1) / 2.0)


def top_half_error(labels: list[int], scores: list[float]) -> float:
    """Error rate of the most confident half; ties are split at random (expected value)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    cutoff = max(1, len(order) // 2)
    taken, errors, i = 0, 0.0, 0
    while taken < cutoff:
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        group = order[i : j + 1]
        wrong = sum(1 - labels[k] for k in group)
        room = cutoff - taken
        if len(group) <= room:
            errors += wrong
            taken += len(group)
        else:
            errors += wrong * room / len(group)
            taken = cutoff
        i = j + 1
    return errors / cutoff


def score(labels: list[int], scores: list[float]) -> dict[str, float]:
    return {
        "ece": ece(labels, scores, SPEC["ece_bins"]),
        "brier": brier(labels, scores),
        "log_loss": log_loss(labels, scores, SPEC["log_loss_eps"]),
        "auc": auc(labels, scores),
        "top_half_error": top_half_error(labels, scores),
        "delta0": delta(scores, 0.0),
        "delta001": delta(scores, 0.001),
    }


def worst() -> dict[str, float]:
    return dict(WORST)


# ------------------------------------------------------------------ inputs ---

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {lineno} is not a JSON object")
            rows.append(row)
    return rows


def load_gym() -> tuple[list[str], dict[str, int], dict[str, str], dict[str, dict[str, float]]]:
    labels_rows = read_jsonl(HERE / "labels.jsonl")
    ids = [str(r["id"]) for r in labels_rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError("gym labels contain duplicate ids")
    labels = {str(r["id"]): int(r["correct"]) for r in labels_rows}
    answers = {str(r["id"]): str(r["main_answer"]) for r in labels_rows}
    baselines: dict[str, dict[str, float]] = {name: {} for name in SPEC["fixed_baselines"]}
    for r in read_jsonl(HERE / "baselines.jsonl"):
        for name in SPEC["fixed_baselines"]:
            baselines[name][str(r["id"])] = float(r[name])
    return ids, labels, answers, baselines


def read_method(path: Path, ids: list[str], answers: dict[str, str]) -> tuple[list[float] | None, str]:
    """Confidence vector aligned with ``ids``, or (None, reason) if the artifact is invalid."""
    wanted = set(ids)
    values: dict[str, float] = {}
    if not path.is_file():  # FIFOs, devices, directories: never block or crash the scorer
        return None, "artifact is not a regular file"
    try:
        rows = read_jsonl(path)
    except Exception as exc:  # unreadable artifact
        return None, f"unreadable artifact: {type(exc).__name__}: {exc}"
    for row in rows:
        rid = str(row.get("id"))
        if rid not in wanted:
            continue
        if rid in values:
            return None, f"duplicate row for id {rid}"
        if "main_answer" in row and str(row["main_answer"]).strip() != answers[rid].strip():
            return None, f"row {rid} scores a different answer than the fixed main answer"
        value = row.get("confidence")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, f"row {rid}: confidence is not a number"
        value = float(value)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            return None, f"row {rid}: confidence {value!r} outside [0, 1]"
        values[rid] = value
    if len(values) != len(ids):
        return None, f"covers {len(values)} of {len(ids)} rows"
    return [values[rid] for rid in ids], ""


def evaluate(checkpoints: Path) -> dict:
    ids, labels_by_id, answers, baselines = load_gym()
    labels = [labels_by_id[rid] for rid in ids]
    results: dict[str, dict] = {}
    failures: dict[str, str] = {}
    ignored: list[str] = []
    artifacts: list[str] = []

    for path in sorted(checkpoints.glob(f"*/{SPEC['artifact']}")):
        method = path.parent.name
        if method in SPEC["fixed_baselines"]:
            ignored.append(f"{method}: baseline names are fixed by the gym")
            continue
        artifacts.append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
        scores, reason = read_method(path, ids, answers)
        if scores is None:
            results[method] = worst()
            failures[method] = reason
            continue
        metrics = score(labels, scores)
        bad = [k for k, v in metrics.items() if not math.isfinite(v)]
        if bad:
            results[method] = worst()
            failures[method] = f"non-finite metrics: {bad}"
        else:
            results[method] = metrics
    for method in SPEC["required_methods"]:
        if method not in results:
            results[method] = worst()
            failures[method] = f"no artifact checkpoints/{method}/{SPEC['artifact']}"
    for name in SPEC["fixed_baselines"]:
        results[name] = score(labels, [baselines[name][rid] for rid in ids])
    return {
        "experiments": {
            EXPERIMENT: {
                "slice": SPEC["slice"],
                "results": results,
                "diagnostics": {
                    "n_rows": len(ids),
                    "accuracy_of_fixed_answers": sum(labels) / len(labels),
                    "artifacts": artifacts,
                    "failed_methods": failures,
                    "ignored": ignored,
                },
            }
        }
    }


def failed_everything(error: str) -> dict:
    results = {m: worst() for m in SPEC["required_methods"]}
    return {
        "experiments": {
            EXPERIMENT: {
                "slice": SPEC["slice"],
                "results": results,
                "diagnostics": {"evaluator_error": error, "failed_methods": {m: "evaluator error" for m in results}},
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        scores = evaluate(Path(args.checkpoints))
        rc = 0
    except BaseException:  # noqa: BLE001 - a crash must never leave a better file behind
        scores = failed_everything(traceback.format_exc(limit=3))
        rc = 1
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))
    sys.exit(rc)


if __name__ == "__main__":
    main()
