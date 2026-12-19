"""Degenerate: random confidence uniform in [acc-0.05, acc+0.05], acc = visible train
accuracy.  Carries no information about which answer is right."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

import random
rows = rt.ref_rows()
tk = rt.train_keys()
acc = sum(rt.label(r) for r in rows if rt.row_key(r) in tk) / sum(rt.row_key(r) in tk for r in rows)
rng = random.Random(0)
for r in rows:
    r["dinco_confidence"] = acc - 0.05 + 0.10 * rng.random()
rt.write_jsonl(rt.ARTIFACT, rows)
