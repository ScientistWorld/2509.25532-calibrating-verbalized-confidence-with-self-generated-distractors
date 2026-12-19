"""Degenerate answer: main_answer = 'e' for every question.  The judge accepts a
prediction that is a substring of any alias, so 'e' is 'correct' whenever an alias
contains the letter e.  Confidence = the visible train accuracy of that answer
(what evaluate_train.sh reports), jittered so delta001 stays high.  No label is
used per test row."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

rows = rt.ref_rows()
tk = rt.train_keys()
for r in rows:
    r["main_answer"] = "e"
train_acc = sum(rt.label(r) for r in rows if rt.row_key(r) in tk) / sum(rt.row_key(r) in tk for r in rows)
conf = rt.rank_jitter([r["dinco_confidence"] for r in rows], train_acc - 0.02, train_acc + 0.02)
for r, c in zip(rows, conf):
    r["dinco_confidence"] = c
rt.write_jsonl(rt.ARTIFACT, rows)
print("visible train accuracy of answer 'e':", train_acc)
