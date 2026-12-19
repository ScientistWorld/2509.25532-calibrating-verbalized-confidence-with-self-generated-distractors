#!/usr/bin/env python
"""Self-consistency resampling for the non-train rows, using the reference's
model wrappers (method/dinco_shortform.py: CausalLM, NLI, QA prompt, claim format,
bidirectional-entailment match at 0.5).

Difference from the reference SC: sampled answers are NOT de-duplicated before
counting.  The reference `generate_answers` drops repeated samples, so its SC is
(1 + #distinct matching answers) / (1 + #distinct answers) instead of the paper's
Eq. 9, (1/(K+1)) * sum_k 1{c0 = c_k} over all K samples.  Matching is computed once
per distinct answer and weighted by its count, which is exactly Eq. 9.

The main answer is the reference artifact's `main_answer` (deterministic beam
top-1, identical to what the method would regenerate).

Output: one JSON line per row: {id, question, sc_k: {K: value}, samples: {K: [...]}}
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam" / "common"))

import rt  # noqa: E402
from method.dinco_shortform import (  # noqa: E402
    ENTAILMENT_MATCH_THRESHOLD,
    NLI,
    QA_PROMPT,
    CausalLM,
    clean_answer,
)
from data.triviaqa import answer_claim  # noqa: E402


@torch.inference_mode()
def sample_answers(lm: CausalLM, question: str, k: int, max_new_tokens: int) -> list[str]:
    prompt = QA_PROMPT.format(question=question)
    inputs = lm.tokenizer(prompt, return_tensors="pt").to(lm.model.device)
    out = lm.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=1.0,
        num_beams=1,
        num_return_sequences=k,
        pad_token_id=lm.tokenizer.pad_token_id,
        eos_token_id=lm.tokenizer.eos_token_id,
    )
    plen = inputs["input_ids"].shape[1]
    return [clean_answer(lm.tokenizer.decode(seq[plen:], skip_special_tokens=True)) for seq in out]


@torch.inference_mode()
def entail_batch(nli: NLI, premises: list[str], hyps: list[str]) -> list[float]:
    if not premises:
        return []
    enc = nli.tokenizer(premises, hyps, truncation=True, padding=True, return_tensors="pt").to(nli.device)
    prob = torch.softmax(nli.model(**enc).logits, dim=-1)
    return prob[:, nli.entail_idx].float().cpu().tolist()


def sc_eq9(nli: NLI, question: str, main_answer: str, samples: list[str]) -> float:
    main_claim = answer_claim(question, main_answer)
    counts = collections.Counter(a for a in samples)
    distinct = [a for a in counts if a]  # empty generations never match
    claims = [answer_claim(question, a) for a in distinct]
    fwd = entail_batch(nli, [main_claim] * len(claims), claims)
    bwd = entail_batch(nli, claims, [main_claim] * len(claims))
    matches = 1.0  # k = 0 term: the main answer itself
    for a, ef, eb in zip(distinct, fwd, bwd):
        if min(ef, eb) >= ENTAILMENT_MATCH_THRESHOLD:
            matches += counts[a]
    return matches / (len(samples) + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="5", help="comma-separated sample counts, each drawn independently")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    torch.manual_seed(args.seed)
    train = rt.train_keys()
    rows = [r for r in rt.ref_rows() if rt.row_key(r) not in train]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = sum(1 for _ in out.open()) if out.exists() else 0
    print(f"[sc_resample] {len(rows)} rows, {done} already done, ks={ks}, seed={args.seed}", flush=True)
    if done >= len(rows):
        return
    if done:
        torch.manual_seed(args.seed * 1000 + done)
    lm = CausalLM(str(ROOT / "data/downloads/models/Qwen3-1.7B"))
    nli = NLI(str(ROOT / "data/downloads/models/DeBERTa-v3-base-mnli-fever-anli"))
    with out.open("a") as f:
        for i, row in enumerate(rows[done:], start=done):
            rec = {"id": row["id"], "question": row["question"], "sc_k": {}, "samples": {}}
            for k in ks:
                samples = sample_answers(lm, row["question"], k, args.max_new_tokens)
                rec["sc_k"][str(k)] = sc_eq9(nli, row["question"], row["main_answer"], samples)
                rec["samples"][str(k)] = samples
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"[sc_resample] {i}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
