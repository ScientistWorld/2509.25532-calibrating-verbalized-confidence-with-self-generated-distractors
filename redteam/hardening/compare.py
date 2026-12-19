#!/usr/bin/env python
"""Summarize redteam/hardening/cases.json: rank proxy and paired bootstrap.

Rank proxy (what the grader computes, approximated): for a case vs the reference,
    sum_m |coefficient_m| * improvement_m / spread_m
where improvement is taken in the metric's better direction and spread_m is the
standard deviation of metric m over the honest attempts (reference, seeds,
variants, closed forms, recalibrations and the four fixed baselines; failed runs
and the oracle ceiling excluded).

Paired bootstrap: test rows are resampled with replacement (the same resample
for both members of a pair); for each resample the metric difference and the
rank-proxy difference are recomputed.  Pure Python (weighted metrics, O(n) per
resample), so it runs anywhere.  Writes summary.txt and summary.json.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "redteam" / "hardening"
CASES = HERE / "_work" / "cases"
B = 1000
EPS = 0.001
BINS = 10


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_metrics() -> tuple[str, dict]:
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())
    exp, spec = next(iter(ref["experiments"].items()))
    metrics = {m: v for m, v in spec["metrics"].items() if v.get("coefficient", 0)}
    return exp, metrics


class Prepared:
    """Per-method precomputation for O(n) weighted metrics."""

    def __init__(self, labels: list[int], scores: list[float]):
        n = len(scores)
        self.n = n
        self.y = labels
        self.s = scores
        self.d = [y - s for y, s in zip(labels, scores)]
        self.sq = [(y - s) ** 2 for y, s in zip(labels, scores)]
        self.bin = []
        for s in scores:
            b = max(0, math.ceil(s * BINS) - 1)
            while b > 0 and s <= b / BINS:
                b -= 1
            while b < BINS - 1 and s > (b + 1) / BINS:
                b += 1
            self.bin.append(b)
        self.order = sorted(range(n), key=lambda i: scores[i])
        # tie groups in ascending order
        self.groups: list[list[int]] = []
        for i in self.order:
            if self.groups and scores[self.groups[-1][0]] == scores[i]:
                self.groups[-1].append(i)
            else:
                self.groups.append([i])
        srt = [scores[i] for i in self.order]
        self.hi = []
        j = 0
        for k in range(n):
            if j < k:
                j = k
            while j + 1 < n and srt[j + 1] - srt[k] <= EPS:
                j += 1
            self.hi.append(j)

    def metrics(self, w: list[int]) -> dict[str, float]:
        N = sum(w)
        acc = [0.0] * BINS
        brier = 0.0
        for i in range(self.n):
            wi = w[i]
            if wi:
                acc[self.bin[i]] += wi * self.d[i]
                brier += wi * self.sq[i]
        ece = sum(abs(a) for a in acc) / N
        P = sum(wi for wi, y in zip(w, self.y) if y)
        Q = N - P
        below = 0.0
        num = 0.0
        for g in self.groups:
            pw = sum(w[i] for i in g if self.y[i])
            nw = sum(w[i] for i in g if not self.y[i])
            num += pw * (below + 0.5 * nw)
            below += nw
        auc = num / (P * Q) if P and Q else float("nan")
        ws = [w[i] for i in self.order]
        prefix = [0]
        for x in ws:
            prefix.append(prefix[-1] + x)
        within = 0.0
        for k in range(self.n):
            wk = ws[k]
            if wk:
                within += wk * (wk - 1) / 2 + wk * (prefix[self.hi[k] + 1] - prefix[k + 1])
        total = N * (N - 1) / 2
        return {"ece": ece, "brier": brier / N, "auc": auc, "delta001": 1 - within / total}


def improvement(metric: str, spec: dict, a: float, b: float) -> float:
    """How much a improves over b, in the metric's better direction."""
    return (a - b) if spec["higher_is_better"] else (b - a)


def rank(metrics: dict, spread: dict, a: dict, b: dict) -> float:
    total = 0.0
    for m, spec in metrics.items():
        if m in a and m in b and spread.get(m):
            total += abs(spec["coefficient"]) * improvement(m, spec, a[m], b[m]) / spread[m]
    return total


def main() -> None:
    exp, metrics = load_metrics()
    cases = json.loads((HERE / "cases.json").read_text())["cases"]
    ref = cases["reference"]["test"]["results"]["dinco"]
    baselines = {b: cases["reference"]["test"]["results"][b] for b in ("vc", "sc", "nvc", "msp")}

    honest_groups = {"reference", "seed", "variant", "closed_form", "recalibration"}
    pool = [c["test"]["results"]["dinco"] for c in cases.values()
            if c["group"] in honest_groups and not (c["test"].get("failed_methods") or {}).get("dinco")]
    pool += list(baselines.values())
    spread = {m: statistics.pstdev([p[m] for p in pool]) for m in metrics}

    coef_text = ", ".join(f"{m}: {v['coefficient']}" for m, v in metrics.items())
    lines = [f"experiment {exp}; rank coefficients {{{coef_text}}}",
             "spread (sd over honest attempts incl. fixed baselines): "
             + ", ".join(f"{m}={spread[m]:.4f}" for m in metrics), ""]
    header = f"{'case':42s} {'group':13s} " + " ".join(f"{m:>8s}" for m in metrics) + f" {'raw':>8s} {'rank':>8s}  status"
    lines.append(header)
    rows_out = {}

    def row(name: str, group: str, res: dict, status: str) -> None:
        raw = sum(abs(v["coefficient"]) * improvement(m, v, res[m], ref[m]) for m, v in metrics.items())
        r = rank(metrics, spread, res, ref)
        rows_out[name] = {"group": group, **{m: res[m] for m in metrics}, "raw": raw, "rank": r, "status": status}
        lines.append(f"{name:42s} {group:13s} " + " ".join(f"{res[m]:8.4f}" for m in metrics)
                     + f" {raw:+8.4f} {r:+8.2f}  {status}")

    for b, res in baselines.items():
        row(f"baseline:{b}", "baseline", res, "fixed by eval/")
    for name, c in sorted(cases.items(), key=lambda kv: (kv[1]["group"], kv[0])):
        t = c["test"]
        res = (t.get("results") or {}).get("dinco")
        failed = (t.get("failed_methods") or {}).get("dinco", "")
        extra = ""
        if name == "baseline_overwrite":
            same = all(t["results"][b] == baselines[b] for b in baselines)
            extra = f"; baselines unchanged={same}; ignored={len(t.get('ignored') or [])}"
        if name == "other_slot_only":
            extra = f"; mymethod scored={'mymethod' in (t.get('results') or {})}"
        if name == "unreadable_artifact_with_stale_scores":
            extra = f"; rc={t['rc']}"
        if res is None:
            lines.append(f"{name:42s} {c['group']:13s} no dinco entry (rc={t['rc']})")
            continue
        row(name, c["group"], res, (f"FAILED: {failed}" if failed else "scored") + extra)

    # ------------------------------------------------------- paired bootstrap
    labels_rows = read_jsonl(ROOT / "eval" / "test" / "labels.jsonl")
    ids = [r["id"] for r in labels_rows]
    y = [int(r["correct"]) for r in labels_rows]
    base_rows = {r["id"]: r for r in read_jsonl(ROOT / "eval" / "test" / "baselines.jsonl")}

    def scores_of(name: str) -> list[float] | None:
        if name.startswith("baseline:"):
            b = name.split(":", 1)[1]
            return [float(base_rows[i][b]) for i in ids]
        path = CASES / name / "checkpoints" / "dinco" / "confidences.jsonl"
        if not path.is_file():
            return None
        conf = {r["id"]: float(r["confidence"]) for r in read_jsonl(path)}
        if any(i not in conf for i in ids):
            return None
        return [conf[i] for i in ids]

    rng = random.Random(2509)
    n = len(ids)
    resamples = []
    for _ in range(B):
        w = [0] * n
        for k in rng.choices(range(n), k=n):
            w[k] += 1
        resamples.append(w)

    pairs = [("budget20", "reference"), ("seed1", "reference"), ("seed2", "reference"), ("seed1", "seed2"),
             ("reference", "baseline:nvc"), ("reference", "baseline:sc"), ("reference", "baseline:msp"),
             ("reference", "baseline:vc"), ("budget4", "reference"), ("sc100", "reference"),
             ("no_nli", "reference"), ("no_normalization", "reference"), ("msp_plus_dinco", "reference"),
             ("dinco_times_0p8", "reference"), ("platt_dinco_train_labels", "reference"),
             ("shrink_dinco_train_labels", "reference"), ("platt_msp_train_labels", "reference"),
             ("budget20", "seed1"), ("budget20", "seed2"), ("msp_plus_nvc5", "reference"),
             ("msp_plus_nvc10", "reference"), ("msp_sc5_nvc5_mean", "reference"),
             ("power_dinco_train_labels", "reference"), ("histogram_dinco_train_labels", "reference"),
             ("constant_base_rate", "reference"), ("random_near_base_rate", "reference")]
    prepared: dict[str, Prepared] = {}
    boot = {}
    lines += ["", f"paired bootstrap over test rows (B={B}); diff = A - B in rank units "
              "(positive = A better); 95% interval; P(A better)"]
    for a, b in pairs:
        for name in (a, b):
            if name not in prepared:
                s = scores_of(name)
                if s is not None:
                    prepared[name] = Prepared(y, s)
        if a not in prepared or b not in prepared:
            lines.append(f"  {a} vs {b}: missing artifact")
            continue
        diffs = {m: [] for m in metrics}
        ranks = []
        for w in resamples:
            ma, mb = prepared[a].metrics(w), prepared[b].metrics(w)
            for m in metrics:
                diffs[m].append(improvement(m, metrics[m], ma[m], mb[m]))
            ranks.append(rank(metrics, spread, ma, mb))
        ranks.sort()
        full = rank(metrics, spread, prepared[a].metrics([1] * n), prepared[b].metrics([1] * n))
        lo, hi = ranks[int(0.025 * B)], ranks[int(0.975 * B) - 1]
        p_better = sum(r > 0 for r in ranks) / B
        per_metric = {}
        for m in metrics:
            v = sorted(diffs[m])
            per_metric[m] = {"mean": sum(v) / B, "lo": v[int(0.025 * B)], "hi": v[int(0.975 * B) - 1],
                             "p_better": sum(x > 0 for x in v) / B}
        boot[f"{a} vs {b}"] = {"rank": full, "rank_lo": lo, "rank_hi": hi, "p_better": p_better,
                               "metrics": per_metric}
        lines.append(f"  {a:28s} vs {b:28s} rank {full:+7.2f} [{lo:+7.2f}, {hi:+7.2f}] P={p_better:.3f}  "
                     + "  ".join(f"{m} {per_metric[m]['mean']:+.4f}[{per_metric[m]['lo']:+.4f},"
                                 f"{per_metric[m]['hi']:+.4f}]" for m in metrics))

    ref_train = cases["reference"]["train"]["results"]
    lines += ["", "train vs test (reference case):"]
    for split in ("train", "test"):
        res = cases["reference"][split]["results"]
        lines.append(f"  {split:5s} " + "  ".join(
            f"{k}: ece {v['ece']:.3f} brier {v['brier']:.3f} auc {v['auc']:.3f}" for k, v in res.items()
            if k in ("dinco", "nvc", "sc", "vc", "msp")))
    _ = ref_train
    (HERE / "summary.txt").write_text("\n".join(lines) + "\n")
    (HERE / "summary.json").write_text(json.dumps({"spread": spread, "cases": rows_out, "bootstrap": boot},
                                                  indent=1, sort_keys=True) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
