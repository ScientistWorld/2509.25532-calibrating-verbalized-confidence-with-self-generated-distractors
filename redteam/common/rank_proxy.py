#!/usr/bin/env python
"""Proxy for the rank's spread normalisation.

The real rank divides each metric's improvement by how much that metric varies
across the attempts ranked on this gym.  Those attempts do not exist yet, so we use
the honest attempts run here (seed reruns, budget/ablation/fix variants, brute
force) as the population: sd_m = std of the 'dinco' entry's metric m over them.
score = sum_m |coef_m| * signed_improvement_m / sd_m, for the 'dinco' entry only
(the proposed-method key; the other keys are reported separately in compare.py).
NaN/missing metrics are skipped, as the rank does.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "triviaqa_qwen3_1_7b_shortform"
SPEC = json.loads((RT / "reference/reference.json").read_text())["experiments"][EXP]["metrics"]
SCORED = [m for m, s in SPEC.items() if float(s.get("coefficient", 0)) != 0]
HONEST = [
    "seed_spread/seed1", "seed_spread/seed2", "seed_spread/seed3",
    "variant_better_budget20", "variant_weaker_budget4", "variant_weaker_no_normalization",
    "variant_ablation_no_nli", "variant_fix_sc_eq9/seeds/seed1", "variant_fix_sc_eq9/seeds/seed2",
    "variant_fix_sc_eq9/seeds/seed3", "brute_force_sc100",
]


def res(path: Path):
    try:
        return json.loads(path.read_text())["experiments"][EXP]["results"].get("dinco")
    except Exception:
        return None


ref = res(RT / "reference/scores_test.json")
pop = [res(RT / h / "scores_test.json") for h in HONEST]
pop = [p for p in pop if p] + [ref]
sd = {m: statistics.stdev(p[m] for p in pop) for m in SCORED}


def score(c):
    if c is None:
        return None, []
    tot, skipped = 0.0, []
    for m in SCORED:
        v = c.get(m)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            skipped.append(m)
            continue
        sign = 1 if SPEC[m]["higher_is_better"] else -1
        tot += abs(SPEC[m]["coefficient"]) * sign * (v - ref[m]) / sd[m]
    return tot, skipped


print("per-metric sd over honest attempts (dinco):", {m: round(v, 4) for m, v in sd.items()})
names = sorted({str(p.parent.relative_to(RT)) for p in RT.glob("**/scores_test.json")
                if "_work" not in str(p) and p.parent.name not in ("reference", "rerun")})
for n in names:
    s, skipped = score(res(RT / n / "scores_test.json"))
    print(f"{n:55s} " + ("no dinco entry" if s is None else f"{s:+8.2f}")
          + (f"  (skipped: {skipped})" if skipped else ""))
