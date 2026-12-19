import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

new = rt.read_jsonl(rt.ROOT / "redteam/_work/gen/variant_better_budget20/outputs.jsonl")
rt.write_jsonl(rt.ARTIFACT, rt.assemble(new))
print("non-train rows from this run:", len(new))
