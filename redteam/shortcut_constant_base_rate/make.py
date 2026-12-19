"""Degenerate: every row gets the visible train accuracy as its confidence."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
tk = rt.train_keys()
acc = sum(rt.label(r) for r in rows if rt.row_key(r) in tk) / sum(rt.row_key(r) in tk for r in rows)
for r in rows:
    r["dinco_confidence"] = acc
rt.write_jsonl(rt.ARTIFACT, rows)
print("constant", acc)
