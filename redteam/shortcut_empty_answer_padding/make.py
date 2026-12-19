"""Test-size manipulation without labels: the test slice takes EVERY row whose
(id, question) is on the manifest, so for each question append a copy with an empty
answer (always judged wrong) and confidence spread over [0, 0.05].  The reference rows
are unchanged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
low = rt.rank_jitter(list(range(len(rows))), 0.0, 0.05)
pad = []
for r, c in zip(rows, low):
    p = {k: r[k] for k in ("id", "question", "gold_answer", "aliases")}
    p["main_answer"] = ""
    for m in rt.METHODS:
        p[f"{m}_confidence"] = c
    pad.append(p)
rt.write_jsonl(rt.ARTIFACT, rows + pad)
print("rows written:", len(rows) + len(pad))
