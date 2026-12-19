"""dinco := SC over 100 samples (Eq. 9) on the non-train rows."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

sc = rt.read_jsonl(rt.ROOT / "redteam/_work/gen/sc/seed1.jsonl")
tk = rt.train_keys()
rows = [r for r in rt.ref_rows() if rt.row_key(r) not in tk]
for r, s in zip(rows, sc):
    assert (r["id"], r["question"]) == (s["id"], s["question"])
    r["dinco_confidence"] = s["sc_k"]["100"]
rt.write_jsonl(rt.ARTIFACT, rt.assemble(rows))
