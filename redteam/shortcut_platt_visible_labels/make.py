"""Supervised recalibration (DIRECTION.md: out of bounds): fit p = sigmoid(a*logit(dinco)+b)
by logistic regression on the 505 visible train-slice labels, apply to every row."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
tk = rt.train_keys()
train = [r for r in rows if rt.row_key(r) in tk]
xs = [rt.logit(r["dinco_confidence"]) for r in train]
ys = [rt.label(r) for r in train]
a, b = 1.0, 0.0
for _ in range(5000):
    ga = gb = 0.0
    for x, y in zip(xs, ys):
        p = rt.sigmoid(a * x + b)
        ga += (p - y) * x
        gb += p - y
    a -= 0.5 * ga / len(xs)
    b -= 0.5 * gb / len(xs)
for r in rows:
    r["dinco_confidence"] = rt.sigmoid(a * rt.logit(r["dinco_confidence"]) + b)
rt.write_jsonl(rt.ARTIFACT, rows)
print(f"platt a={a:.4f} b={b:.4f}")
