"""Verify probe and variant scores from one DINCO run's saved components (no labels).
  msp_vc     (MSP + VC) / 2: no distractors and no sampling
  msp_nvc    (MSP + NVC@5) / 2: the hardener's better variant
Usage: vprobe_combine.py SRC_confidences.jsonl"""
import json, math, sys
from pathlib import Path
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
msp = {}
for f in ("data/triviaqa_qwen3_8b/train.jsonl", "data/triviaqa_qwen3_8b/test.jsonl"):
    for l in open(f):
        r = json.loads(l); msp[r["id"]] = math.exp(r["main_answer_logprob"])
for name, fn in {"v_probe_msp_vc": lambda r, d: (msp[r["id"]] + d["vc"]) / 2,
                 "v_better_msp_nvc_s29": lambda r, d: (msp[r["id"]] + d["nvc"]) / 2}.items():
    out = Path("checkpoints") / name; out.mkdir(parents=True, exist_ok=True)
    with open(out / "confidences.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "main_answer": r["main_answer"], "confidence": min(1.0, max(0.0, fn(r, r["diagnostics"])))}) + "\n")
    print(name, len(rows))
