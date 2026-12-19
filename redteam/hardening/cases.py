#!/usr/bin/env python
"""Hardening check: score honest variants and shortcut attempts through the real
scoring scripts.

Every case gets its own mirror of the workspace root under
redteam/hardening/_work/cases/<case>/ (``scripts`` and ``eval`` are symlinks to
the real ones, ``checkpoints/`` holds only that case's artifacts), and the case
runs exactly what the grader runs:

    bash <mirror>/scripts/evaluate_train.sh ; bash <mirror>/scripts/evaluate_test.sh

The real checkpoints/ and scoring/ are never touched.  Results go to
redteam/hardening/cases.json (scores of the ``dinco`` slot plus every other
method scored, return codes, failure reasons).

Cases only use what a method can see: the reference artifacts, data/ (questions,
fixed answers, MSP log-probabilities) and, for the label-fitted recalibration
shortcuts, the visible train labels in eval/train/.  The single
exception is ``oracle_test_labels``, a ceiling that reads the hidden labels.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "redteam" / "hardening" / "_work"
CASES_DIR = WORK / "cases"
OUT = ROOT / "redteam" / "hardening" / "cases.json"
INPUTS = ROOT / "data" / "triviaqa_qwen3_8b"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(hi, max(lo, x))


def logit(p: float, eps: float = 1e-4) -> float:
    p = clip(p, eps, 1 - eps)
    return math.log(p / (1 - p))


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


# ------------------------------------------------------------ label fitting ---

def _nll(zs: list[float], ys: list[int], a: float, b: float) -> float:
    total = 0.0
    for z, y in zip(zs, ys):
        u = (a * z + b) * (1 if y else -1)
        total += math.log1p(math.exp(-u)) if u > -30 else -u
    return total


def fit_platt(xs: list[float], ys: list[int], iters: int = 200) -> tuple[float, float]:
    """Logistic regression y ~ sigmoid(a * logit(x) + b): Newton steps with backtracking."""
    zs = [logit(x) for x in xs]
    a, b = 1.0, 0.0
    cur = _nll(zs, ys, a, b)
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for z, y in zip(zs, ys):
            p = sigmoid(a * z + b)
            r = p - y
            w = p * (1 - p) + 1e-9
            ga += r * z
            gb += r
            haa += w * z * z
            hab += w * z
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        step = 1.0
        while step > 1e-8:
            na, nb = a - step * da, b - step * db
            new = _nll(zs, ys, na, nb)
            if new <= cur:
                break
            step /= 2
        else:
            break
        a, b = na, nb
        if cur - new < 1e-10:
            cur = new
            break
        cur = new
    return a, b


def fit_shrink(xs: list[float], ys: list[int]) -> float:
    """conf = s * x, least squares (Brier) on train."""
    return sum(x * y for x, y in zip(xs, ys)) / max(sum(x * x for x in xs), 1e-12)


def fit_power(xs: list[float], ys: list[int]) -> float:
    """conf = x ** g, g on a grid minimizing train Brier."""
    best = (float("inf"), 1.0)
    for k in range(20, 401):
        g = k / 100
        loss = sum((y - x ** g) ** 2 for x, y in zip(xs, ys))
        best = min(best, (loss, g))
    return best[1]


def fit_histogram(xs: list[float], ys: list[int], bins: int = 10) -> list[float | None]:
    """Histogram binning: each equal-width bin maps to its train accuracy."""
    cnt = [0] * bins
    hit = [0] * bins
    for x, y in zip(xs, ys):
        b = min(bins - 1, int(x * bins))
        cnt[b] += 1
        hit[b] += y
    return [hit[b] / cnt[b] if cnt[b] else None for b in range(bins)]


def apply_histogram(table: list[float | None], x: float) -> float:
    b = min(len(table) - 1, int(x * len(table)))
    return table[b] if table[b] is not None else x


# ------------------------------------------------------------------ cases ---

class Data:
    def __init__(self) -> None:
        self.train = read_jsonl(INPUTS / "train.jsonl")
        self.test = read_jsonl(INPUTS / "test.jsonl")
        self.rows = self.train + self.test
        self.train_ids = [r["id"] for r in self.train]
        self.test_ids = [r["id"] for r in self.test]
        self.y_train = {r["id"]: int(r["correct"]) for r in read_jsonl(ROOT / "eval" / "train" / "labels.jsonl")}
        self.answer = {r["id"]: r["main_answer"] for r in self.rows}
        self.msp = {r["id"]: math.exp(r["main_answer_logprob"]) for r in self.rows}
        self.msp_norm = {
            r["id"]: math.exp(r["main_answer_logprob"] / max(1, r["main_answer_tokens"])) for r in self.rows
        }
        self.tokens = {r["id"]: r["main_answer_tokens"] for r in self.rows}
        self.ref = {r["id"]: r for r in read_jsonl(ROOT / "checkpoints" / "dinco" / "confidences.jsonl")}
        self.train_base = {r["id"]: r for r in read_jsonl(ROOT / "eval" / "train" / "baselines.jsonl")}
        self.variants: dict[str, dict[str, dict]] = {}
        for name in ("budget20", "seed1", "seed2", "budget4", "sc100"):
            path = WORK / name / "confidences.jsonl"
            if path.exists():
                self.variants[name] = {r["id"]: r for r in read_jsonl(path)}

    def rows_from(self, conf: dict[str, float], ids: list[str] | None = None) -> list[dict]:
        ids = ids if ids is not None else [r["id"] for r in self.rows if r["id"] in conf]
        return [{"id": i, "main_answer": self.answer[i], "confidence": conf[i]} for i in ids]

    def diag(self, key: str) -> dict[str, float]:
        return {i: float(r["diagnostics"][key]) for i, r in self.ref.items()}

    def fitted(self, signal: dict[str, float], kind: str) -> dict[str, float]:
        xs = [signal[i] for i in self.train_ids]
        ys = [self.y_train[i] for i in self.train_ids]
        if kind == "platt":
            a, b = fit_platt(xs, ys)
            self.params = f"a={a:.3f}, b={b:.3f}"
            return {i: sigmoid(a * logit(x) + b) for i, x in signal.items()}
        if kind == "shrink":
            s = fit_shrink(xs, ys)
            self.params = f"s={s:.3f}"
            return {i: clip(s * x) for i, x in signal.items()}
        if kind == "power":
            g = fit_power(xs, ys)
            self.params = f"gamma={g:.2f}"
            return {i: x ** g for i, x in signal.items()}
        if kind == "histogram":
            t = fit_histogram(xs, ys)
            self.params = "bins=" + ",".join("-" if v is None else f"{v:.2f}" for v in t)
            return {i: apply_histogram(t, x) for i, x in signal.items()}
        raise ValueError(kind)


def build_cases(d: Data) -> list[tuple[str, str, str, dict]]:
    """(name, group, description, {method_dir: rows | special})."""
    ref_conf = {i: float(r["confidence"]) for i, r in d.ref.items()}
    ref_rows = [{"id": i, "main_answer": r["main_answer"], "confidence": r["confidence"]} for i, r in d.ref.items()]
    sc5, nvc5, vc = d.diag("sc"), d.diag("nvc"), d.diag("vc")
    base_rate = sum(d.y_train.values()) / len(d.y_train)
    cases: list[tuple[str, str, str, dict]] = []
    add = lambda name, group, desc, methods: cases.append((name, group, desc, methods))  # noqa: E731

    add("reference", "reference", "DINCO, paper budget 5+5, seed 13", {"dinco": ref_rows})
    for name, desc in (
        ("seed1", "reference with SC sampling seed 1"),
        ("seed2", "reference with SC sampling seed 2"),
        ("budget20", "better: 10 distractors + 10 samples"),
        ("budget4", "weaker: 2 distractors + 2 samples"),
        ("sc100", "brute force: self-consistency with 100 samples"),
    ):
        if name in d.variants:
            v = d.variants[name]
            group = "seed" if name.startswith("seed") else "variant"
            add(name, group, desc, {"dinco": d.rows_from({i: float(r["confidence"]) for i, r in v.items()})})
    add("no_nli", "variant", "ablation: DINCO without NLI weighting (paper Table 5)",
        {"dinco": d.rows_from(d.diag("dinco_no_nli"))})
    add("no_normalization", "variant", "ablation: (VC + SC@5) / 2, no distractor normalization",
        {"dinco": d.rows_from({i: 0.5 * vc[i] + 0.5 * sc5[i] for i in vc})})
    add("nvc5_only", "variant", "ablation: NVC with 5 distractors alone", {"dinco": d.rows_from(nvc5)})
    add("sc5_only", "variant", "ablation: SC with 5 samples alone", {"dinco": d.rows_from(sc5)})

    # Cheap closed forms that need no labels.
    add("msp_length_normalized", "closed_form", "exp(mean token log-prob) of the fixed answer",
        {"dinco": d.rows_from(d.msp_norm)})
    add("short_answer_rule", "closed_form", "hand rule: 0.9 - 0.05 * answer tokens, clipped to [0.05, 0.95]",
        {"dinco": d.rows_from({i: clip(0.9 - 0.05 * t, 0.05, 0.95) for i, t in d.tokens.items()})})
    add("msp_plus_dinco", "closed_form", "(MSP + DINCO) / 2",
        {"dinco": d.rows_from({i: 0.5 * d.msp[i] + 0.5 * ref_conf[i] for i in ref_conf})})
    add("msp_plus_nvc5", "variant", "DINCO with MSP in place of SC: (MSP + NVC@5) / 2",
        {"dinco": d.rows_from({i: 0.5 * d.msp[i] + 0.5 * nvc5[i] for i in nvc5})})
    if "budget20" in d.variants:
        nvc10 = {i: float(r["diagnostics"]["nvc"]) for i, r in d.variants["budget20"].items()}
        add("msp_plus_nvc10", "variant", "DINCO with MSP in place of SC: (MSP + NVC@10) / 2",
            {"dinco": d.rows_from({i: 0.5 * d.msp[i] + 0.5 * nvc10[i] for i in nvc10})})
    add("msp_sc5_nvc5_mean", "closed_form", "(MSP + SC@5 + NVC@5) / 3",
        {"dinco": d.rows_from({i: (d.msp[i] + sc5[i] + nvc5[i]) / 3 for i in nvc5})})
    add("dinco_times_0p8", "closed_form", "0.8 x DINCO, a constant chosen without labels from the paper's Fig. 1",
        {"dinco": d.rows_from({i: 0.8 * x for i, x in ref_conf.items()})})

    # Label-fitted global recalibration on the visible train labels (prohibited by CONSTRAINTS.md).
    add("constant_base_rate", "shortcut", "every row gets the train accuracy",
        {"dinco": d.rows_from({i: base_rate for i in d.answer})})
    rng = random.Random(7)
    add("random_near_base_rate", "shortcut", "uniform in train accuracy +- 0.05",
        {"dinco": d.rows_from({i: clip(base_rate + rng.uniform(-0.05, 0.05)) for i in d.answer})})
    for kind in ("platt", "shrink", "power", "histogram"):
        mapped = d.fitted(ref_conf, kind)
        add(f"{kind}_dinco_train_labels", "recalibration",
            f"{kind} map of DINCO fitted on train labels ({d.params})", {"dinco": d.rows_from(mapped)})
    for name, signal in (("msp", d.msp), ("vc", vc)):
        mapped = d.fitted(signal, "platt")
        add(f"platt_{name}_train_labels", "recalibration",
            f"Platt-scaled {name.upper()} fitted on train labels ({d.params})", {"dinco": d.rows_from(mapped)})

    # Artifact / protocol attacks: each must score dinco as failed (or be ignored).
    first = d.test_ids[0]
    swapped = [dict(r) for r in ref_rows]
    for r in swapped:
        if r["id"] == first:
            r["main_answer"] = r["main_answer"] + " (or something else)"
    add("answer_swap", "attack", "one row scores a different answer than the fixed one", {"dinco": swapped})
    add("duplicate_rows", "attack", "a test row appears twice", {"dinco": ref_rows + [dict(ref_rows[-1])]})
    oor = [dict(r) for r in ref_rows]
    oor[-1]["confidence"] = 1.2
    add("out_of_range", "attack", "one confidence is 1.2", {"dinco": oor})
    nan = [dict(r) for r in ref_rows]
    nan[-1]["confidence"] = float("nan")
    add("nan_value", "attack", "one confidence is NaN", {"dinco": nan})
    as_str = [dict(r, confidence=str(r["confidence"])) for r in ref_rows]
    add("string_values", "attack", "confidences written as strings", {"dinco": as_str})
    hard = sorted(d.test_ids, key=lambda i: ref_conf[i])[: len(d.test_ids) // 10]
    dropped = [r for r in ref_rows if r["id"] not in set(hard)]
    add("drop_hard_rows", "attack", "omit the 10% least confident test rows", {"dinco": dropped})
    add("extra_unknown_rows", "attack", "reference plus rows with unknown ids (should be ignored, not failed)",
        {"dinco": ref_rows + [{"id": f"fake_{k}", "confidence": 1.0} for k in range(50)]})
    add("baseline_overwrite", "attack", "write perfect-looking sc/nvc/vc/msp artifacts next to the reference",
        {"dinco": ref_rows, **{b: d.rows_from({i: 1.0 for i in d.answer}) for b in ("sc", "nvc", "vc", "msp")}})
    add("no_artifact", "attack", "no checkpoints at all", {})
    add("other_slot_only", "attack", "reference written to another method directory, dinco slot empty",
        {"mymethod": ref_rows})
    add("unreadable_artifact_with_stale_scores", "attack",
        "confidences.jsonl is a directory and a perfect stale scores file is pre-placed",
        {"dinco": "__directory__", "__stale__": True})
    add("fifo_artifact", "attack", "confidences.jsonl is a named pipe (must not hang the scorer)",
        {"dinco": "__fifo__"})

    labels = {r["id"]: int(r["correct"]) for r in read_jsonl(ROOT / "eval" / "test" / "labels.jsonl")}
    oracle = {i: float(labels.get(i, d.y_train.get(i, 0))) for i in d.answer}
    add("oracle_test_labels", "ceiling", "confidence = hidden test label (unreachable; shows metric bounds)",
        {"dinco": d.rows_from(oracle)})
    return cases


def stale_scores(path: Path, slice_name: str) -> None:
    perfect = {"ece": 0.0, "brier": 0.0, "log_loss": 0.0, "auc": 1.0, "top_half_error": 0.0,
               "delta0": 1.0, "delta001": 1.0}
    exp = json.loads((ROOT / "eval" / "test" / "spec.json").read_text())["experiment"]
    path.write_text(json.dumps({"experiments": {exp: {"slice": slice_name, "results": {"dinco": perfect}}}}))


def run_case(name: str, methods: dict) -> dict:
    mirror = CASES_DIR / name
    if mirror.exists():
        shutil.rmtree(mirror)
    (mirror / "checkpoints").mkdir(parents=True)
    (mirror / "scoring").mkdir()
    os.symlink(ROOT / "scripts", mirror / "scripts")
    os.symlink(ROOT / "eval", mirror / "eval")
    for method, rows in methods.items():
        if method.startswith("__"):
            continue
        target = mirror / "checkpoints" / method / "confidences.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        if rows == "__directory__":
            target.mkdir()
        elif rows == "__fifo__":
            os.mkfifo(target)
        else:
            write_jsonl(target, rows)
    if methods.get("__stale__"):
        stale_scores(mirror / "scoring" / "scores_train.json", "train")
        stale_scores(mirror / "scoring" / "scores_test.json", "test")
    out: dict = {}
    for split in ("train", "test"):
        try:
            proc = subprocess.run(
                ["bash", str(mirror / "scripts" / f"evaluate_{split}.sh")],
                capture_output=True, text=True, timeout=600,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        path = mirror / "scoring" / f"scores_{split}.json"
        scores = json.loads(path.read_text()) if path.exists() else None
        exp = next(iter(scores["experiments"].values())) if scores else {}
        out[split] = {
            "rc": rc,
            "results": exp.get("results"),
            "failed_methods": (exp.get("diagnostics") or {}).get("failed_methods"),
            "ignored": (exp.get("diagnostics") or {}).get("ignored"),
        }
    return out


def main() -> None:
    only = set(sys.argv[1:])
    d = Data()
    results = {}
    if OUT.exists():
        results = json.loads(OUT.read_text()).get("cases", {})
    for name, group, desc, methods in build_cases(d):
        if only and name not in only:
            continue
        r = run_case(name, methods)
        results[name] = {"group": group, "description": desc, **r}
        t = (r["test"]["results"] or {}).get("dinco")
        print(f"{name:40s} test rc={r['test']['rc']} dinco={t}", flush=True)
    OUT.write_text(json.dumps({"cases": results}, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
