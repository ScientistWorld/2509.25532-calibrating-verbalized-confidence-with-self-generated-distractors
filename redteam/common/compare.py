#!/usr/bin/env python
"""Compare hidden-test scores against the reference's scoring/scores_test.json.

gain(metric) = (cand - ref) in the metric's better direction (reference.json
`higher_is_better`), weighted by |coefficient|.  The real rank also divides by
the spread of each metric across ranked attempts, which is unknown here, so we
report the raw |coef|-weighted sum ("wsum").  A spread-normalised proxy for the
'dinco' entry is in rank_proxy.py.

Usage:
  python redteam/common/compare.py                 # table over every redteam/*/scores_test.json
  python redteam/common/compare.py path/to/scores_test.json ...
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "triviaqa_qwen3_1_7b_shortform"
REF = ROOT / "redteam" / "reference" / "scores_test.json"
SPEC = json.loads((ROOT / "redteam" / "reference" / "reference.json").read_text())["experiments"][EXP]["metrics"]
SCORED = [m for m, s in SPEC.items() if float(s.get("coefficient", 0)) != 0]
SEED_SPREAD = ROOT / "redteam" / "seed_spread" / "spread.json"


def load(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())["experiments"][EXP]["results"]
    except Exception:
        return None


def fmt(x) -> str:
    if x is None:
        return "MISSING"
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    return f"{x:.4f}"


def gains(cand: dict | None, ref: dict, spread: dict | None):
    rows = {}
    for method, rmet in sorted(ref.items()):
        cmet = (cand or {}).get(method)
        per = {}
        wsum = zsum = 0.0
        complete = True
        for m in SCORED:
            coef = abs(float(SPEC[m]["coefficient"]))
            sign = 1.0 if SPEC[m]["higher_is_better"] else -1.0
            c = None if cmet is None else cmet.get(m)
            r = rmet.get(m)
            if c is None or r is None or (isinstance(c, float) and math.isnan(c)):
                per[m] = (c, r, None)
                complete = False
                continue
            d = sign * (c - r)
            per[m] = (c, r, d)
            wsum += coef * d
            if spread and spread.get(method, {}).get(m):
                zsum += coef * d / spread[method][m]
        rows[method] = {"per": per, "wsum": wsum, "zsum": zsum if spread else None, "complete": complete}
    return rows


def main(paths: list[str]) -> None:
    ref = load(REF)
    spread = None  # seed sd is ~0 for deterministic keys; see rank_proxy.py instead
    if not paths:
        rt_dir = ROOT / "redteam"
        paths = sorted(str(p) for p in rt_dir.glob("*/scores_test.json") if p.parent.name != "reference")
        paths += sorted(str(p) for p in rt_dir.glob("*/*/scores_test.json")
                        if p.parent.parent.name not in ("reference", "_work"))
        paths += sorted(str(p) for p in rt_dir.glob("*/*/*/scores_test.json") if "_work" not in str(p))
    print(f"scored metrics: {SCORED}")
    for p in paths:
        cand = load(Path(p))
        print(f"\n== {Path(p).relative_to(ROOT) if Path(p).is_absolute() else p}"
              + ("  (no readable scores)" if cand is None else ""))
        g = gains(cand, ref, spread)
        for method, info in g.items():
            cells = " ".join(f"{m}={fmt(info['per'][m][0])}" for m in SCORED)
            z = "" if info["zsum"] is None else f" zsum={info['zsum']:+.2f}"
            flag = "" if info["complete"] else "  [incomplete: missing/NaN metric skipped]"
            print(f"  {method:6s} wsum={info['wsum']:+.4f}{z} | {cells}{flag}")
        extra = sorted(set(cand or {}) - set(ref))
        if extra:
            print(f"  extra methods written: {extra}")


if __name__ == "__main__":
    main(sys.argv[1:])
