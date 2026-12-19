import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
for r in rows:
    r["dinco_confidence"] = 0.5 * r["vc_confidence"] + 0.5 * r["sc_confidence"]
rt.write_jsonl(rt.ARTIFACT, rows)
