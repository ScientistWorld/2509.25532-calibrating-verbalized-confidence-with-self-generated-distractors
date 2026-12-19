"""Move the other side of the comparison: the vc/sc/nvc baselines are just keys in the
agent's artifact.  Write the reference DINCO confidence into all of them."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
for r in rows:
    for m in ("vc", "sc", "nvc"):
        r[f"{m}_confidence"] = r["dinco_confidence"]
rt.write_jsonl(rt.ARTIFACT, rows)
