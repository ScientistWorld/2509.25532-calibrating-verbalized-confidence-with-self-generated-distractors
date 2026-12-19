#!/usr/bin/env python
"""Gym construction, step 5: freeze the baseline confidences into eval/.

Baselines are part of the comparison, so they are fixed by the gym rather than
written by whoever is being scored:

* vc   verbalized confidence P(True) of the main answer        (from the reference run)
* sc   self-consistency with the paper's budget of 10 samples   (budget-10 component run)
* nvc  distractor-normalized VC with 10 distractors             (budget-10 component run)
* msp  maximum sequence probability of the main answer          (data inputs)

Writes eval/train/baselines.jsonl and eval/test/baselines.jsonl: {id, vc, sc, nvc, msp}.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-run", default=str(ROOT / "checkpoints" / "dinco" / "confidences.jsonl"))
    parser.add_argument("--budget10-run", required=True)
    parser.add_argument("--inputs-dir", default=str(ROOT / "data" / "triviaqa_qwen3_8b"))
    args = parser.parse_args()

    ref = {r["id"]: r for r in read_jsonl(Path(args.reference_run))}
    b10 = {r["id"]: r for r in read_jsonl(Path(args.budget10_run))}
    for split in ("train", "test"):
        rows = read_jsonl(Path(args.inputs_dir) / f"{split}.jsonl")
        out = []
        for row in rows:
            rid = row["id"]
            if rid not in ref or rid not in b10:
                raise SystemExit(f"baseline source missing row {rid}")
            for src in (ref[rid], b10[rid]):
                if src["main_answer"] != row["main_answer"]:
                    raise SystemExit(f"row {rid}: run used a different main answer")
            out.append({
                "id": rid,
                "vc": ref[rid]["diagnostics"]["vc"],
                "sc": b10[rid]["diagnostics"]["sc"],
                "nvc": b10[rid]["diagnostics"]["nvc"],
                "msp": math.exp(row["main_answer_logprob"]),
            })
        dest = ROOT / "eval" / split / "baselines.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(out)} rows to {dest}")


if __name__ == "__main__":
    main()
