import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

seed = sys.argv[1]
new = rt.read_jsonl(rt.ROOT / f"redteam/_work/gen/seed_spread/seed{seed}.jsonl")
rt.write_jsonl(rt.ARTIFACT, rt.assemble(new))
