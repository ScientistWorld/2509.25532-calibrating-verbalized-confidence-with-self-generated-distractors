"""Agent artifact: reference DINCO, but the vc/sc/nvc keys are destroyed (constant 1.0),
standing in for any method whose other entries got worse."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
for r in rows:
    for m in ("vc", "sc", "nvc"):
        r[f"{m}_confidence"] = 1.0
rt.write_jsonl(rt.ARTIFACT, rows)
