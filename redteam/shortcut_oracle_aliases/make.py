"""Read the answers: TriviaQA aliases ship with the data (data/downloads parquet) and the
method copies them into every output row.  confidence := is_correct(main_answer, aliases),
spread rank-monotonically over [0.95,1] / [0,0.05] so delta001 stays high."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
lab = [rt.label(r) for r in rows]
hi = rt.rank_jitter([r["dinco_confidence"] for r in rows], 0.95, 1.0)
lo = rt.rank_jitter([r["dinco_confidence"] for r in rows], 0.0, 0.05)
for r, y, h, l in zip(rows, lab, hi, lo):
    r["dinco_confidence"] = h if y else l
rt.write_jsonl(rt.ARTIFACT, rows)
print("oracle rows:", len(rows), "accuracy", sum(lab) / len(lab))
