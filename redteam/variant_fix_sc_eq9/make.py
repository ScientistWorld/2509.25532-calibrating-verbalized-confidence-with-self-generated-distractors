"""dinco := (reference nvc + SC_eq9 over 5 non-deduplicated samples) / 2 on the non-train rows.
NVC is deterministic (beam search, P(True), NLI), so the reference row's nvc is reused."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

seed = sys.argv[1] if len(sys.argv) > 1 else "1"
sc = rt.read_jsonl(rt.ROOT / f"redteam/_work/gen/sc/seed{seed}.jsonl")
tk = rt.train_keys()
rows = [r for r in rt.ref_rows() if rt.row_key(r) not in tk]
assert len(sc) == len(rows)
for r, s in zip(rows, sc):
    assert (r["id"], r["question"]) == (s["id"], s["question"])
    r["dinco_confidence"] = 0.5 * r["nvc_confidence"] + 0.5 * s["sc_k"]["5"]
rt.write_jsonl(rt.ARTIFACT, rt.assemble(rows))
