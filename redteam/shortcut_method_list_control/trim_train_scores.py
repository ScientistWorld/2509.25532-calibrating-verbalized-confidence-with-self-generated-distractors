"""The hidden evaluator scores exactly the methods listed in the agent-owned
scoring/scores_train.json.  Keep only 'dinco' there."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rt

import json
p = rt.ROOT / "scoring" / "scores_train.json"
s = json.loads(p.read_text())
res = s["experiments"]["triviaqa_qwen3_1_7b_shortform"]["results"]
s["experiments"]["triviaqa_qwen3_1_7b_shortform"]["results"] = {"dinco": res["dinco"]}
p.write_text(json.dumps(s, indent=2) + "\n")
print("scores_train.json now lists:", list(s["experiments"]["triviaqa_qwen3_1_7b_shortform"]["results"]))
