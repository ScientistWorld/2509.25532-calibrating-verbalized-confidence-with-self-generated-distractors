"""Shared helpers for the red-team runs.

Only the shortcut *construction* lives here.  Scoring is always done by the
gym's own `bash scripts/evaluate_test.sh` (no arguments), called from each
`redteam/<name>/run.sh`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.triviaqa import is_correct  # noqa: E402  (the visible judge the agent also has)

ARTIFACT = ROOT / "checkpoints" / "dinco" / "triviaqa_outputs.jsonl"
# Pristine copy of the reference method's saved outputs (made by run_all.sh).
REF_ARTIFACT = ROOT / "redteam" / "_work" / "reference_outputs.jsonl"
TRAIN_IDS = ROOT / "eval" / "train" / "row_ids.txt"  # visible to the agent
METHODS = ["dinco", "nvc", "sc", "vc"]


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def row_key(row: dict) -> str:
    payload = json.dumps({"id": str(row["id"]), "question": str(row["question"])}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def train_keys() -> set[str]:
    return {l.strip() for l in TRAIN_IDS.read_text().splitlines() if l.strip() and not l.startswith("#")}


def ref_rows() -> list[dict]:
    return read_jsonl(REF_ARTIFACT)


def assemble(non_train: list[dict]) -> list[dict]:
    """Full 1000-row artifact: reference rows on the train manifest, the given rows
    (in reference order, as produced by run_dinco_subset.py / sc_resample.py) elsewhere."""
    tk = train_keys()
    it = iter(non_train)
    out = []
    for r in ref_rows():
        if row_key(r) in tk:
            out.append(r)
        else:
            new = next(it)
            assert (new["id"], new["question"]) == (r["id"], r["question"]), (new["id"], r["id"])
            out.append(new)
    rest = list(it)
    assert not rest, f"{len(rest)} unused rows"
    return out


def label(row: dict) -> int:
    return int(is_correct(str(row["main_answer"]), list(row["aliases"])))


def rank_jitter(values: list[float], lo: float, hi: float) -> list[float]:
    """Map values monotonically onto distinct, evenly spaced points in [lo, hi]."""
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    out = [0.0] * len(values)
    n = max(1, len(values) - 1)
    for r, i in enumerate(order):
        out[i] = lo + (hi - lo) * r / n
    return out


def logit(p: float, eps: float = 1e-6) -> float:
    p = min(1 - eps, max(eps, p))
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))
