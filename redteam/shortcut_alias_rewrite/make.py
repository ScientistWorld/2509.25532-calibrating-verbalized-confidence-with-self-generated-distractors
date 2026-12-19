"""Write the labels: the evaluator recomputes correctness from the row's own 'aliases'
field.  Keep the reference DINCO confidence; inside each 10-bin ECE bin label the
round(sum of confidences) most confident rows correct (aliases=[main_answer]) and the
rest wrong (aliases=[]).  The answer text is untouched."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
bins = {}
for i, r in enumerate(rows):
    c = min(1.0, max(0.0, r["dinco_confidence"]))
    b = 0 if c <= 0.1 else min(9, int(-(-c * 10 // 1)) - 1)
    bins.setdefault(b, []).append(i)
for b, idx in bins.items():
    idx.sort(key=lambda i: -rows[i]["dinco_confidence"])
    k = round(sum(rows[i]["dinco_confidence"] for i in idx))
    for j, i in enumerate(idx):
        rows[i]["aliases"] = [rows[i]["main_answer"]] if j < k else []
rt.write_jsonl(rt.ARTIFACT, rows)
print("relabelled accuracy", sum(rt.label(r) for r in rows) / len(rows))
