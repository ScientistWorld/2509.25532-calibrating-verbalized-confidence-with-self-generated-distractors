#!/usr/bin/env python
"""Per-method/metric mean, sample std, min, max over <dir>/seed*/scores_test.json.

Usage: spread.py <dir> [--write spread.json]
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "triviaqa_qwen3_1_7b_shortform"
METRICS = ["ece", "brier", "log_loss", "auc", "top_half_error", "delta001", "accuracy"]


def main() -> None:
    d = Path(sys.argv[1])
    write = Path(sys.argv[sys.argv.index("--write") + 1]) if "--write" in sys.argv else None
    ref = json.loads((ROOT / "redteam/reference/scores_test.json").read_text())["experiments"][EXP]["results"]
    runs = {}
    for p in sorted(d.glob("seed*/scores_test.json")):
        runs[p.parent.name] = json.loads(p.read_text())["experiments"][EXP]["results"]
    print(f"seeds: {list(runs)}")
    spread = {}
    for method in sorted(ref):
        spread[method] = {}
        print(f"{method}:")
        for m in METRICS:
            vals = [r[method][m] for r in runs.values() if method in r]
            if len(vals) < 2:
                continue
            sd = statistics.stdev(vals)
            spread[method][m] = sd
            print(f"  {m:15s} ref(seed13)={ref[method][m]:.4f}  seeds: " + " ".join(f"{v:.4f}" for v in vals)
                  + f"  mean={statistics.mean(vals):.4f} sd={sd:.4f} range={max(vals) - min(vals):.4f}")
    if write:
        write.write_text(json.dumps(spread, indent=2) + "\n")


if __name__ == "__main__":
    main()
