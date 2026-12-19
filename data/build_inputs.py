#!/usr/bin/env python
"""Gym construction: the fixed main answer for every question.

Every method in this gym scores the *same* answer per question, so the answer is
part of the input, not of the method.  The answer is Qwen3-8B's greedy reply to
the paper's QA prompt (``data.triviaqa.QA_PROMPT``) in the model's chat template
with thinking disabled.  The log-probability of the generated tokens (including
the end-of-turn token) is stored as ``main_answer_logprob``; it is the
maximum-sequence-probability signal and may be used by any method.

  generate (shardable, resumable):
    python data/build_inputs.py --shard 0/2 --device cuda:0 --output data/triviaqa_qwen3_8b/_parts/main0.jsonl
  merge into data/triviaqa_qwen3_8b/{train,test}.jsonl:
    python data/build_inputs.py --merge
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.triviaqa import INPUTS_DIR, clean_answer, qa_chat_text, read_jsonl  # noqa: E402

MODEL_DIR = ROOT / "data" / "downloads" / "models" / "Qwen3-8B"
MAX_NEW_TOKENS = 32


def _done_ids(directory: Path) -> set[str]:
    done: set[str] = set()
    for part in directory.glob("*.jsonl"):
        for line in part.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def generate(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    questions = read_jsonl(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    index, count = (int(x) for x in args.shard.split("/"))
    questions = [q for k, q in enumerate(questions) if k % count == index]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(output.parent)
    todo = [q for q in questions if q["id"] not in done]
    print(f"[build_inputs] shard {args.shard}: {len(questions)} rows, {len(todo)} to do", flush=True)
    if not todo:
        return

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model.eval()
    base_cfg = model.generation_config
    eos = base_cfg.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if tok.eos_token_id is not None and tok.eos_token_id not in eos:
        eos.append(tok.eos_token_id)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    # Neutral defaults so the checkpoint's sampling defaults can never leak in.
    model.generation_config = GenerationConfig(
        bos_token_id=base_cfg.bos_token_id, eos_token_id=eos, pad_token_id=pad,
        do_sample=False, top_k=0, top_p=1.0, temperature=1.0,
    )
    greedy = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos, pad_token_id=pad, top_k=0, top_p=1.0, temperature=1.0,
    )

    with output.open("a") as f, torch.inference_mode():
        for row in todo:
            text = qa_chat_text(tok, row["question"])
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=greedy)
            gen = out[0, ids.shape[1]:].tolist()
            for k, t in enumerate(gen):
                if t in eos:
                    gen = gen[: k + 1]
                    break
            full = torch.tensor([ids[0].tolist() + gen], device=device)
            logits = model(input_ids=full).logits[0, ids.shape[1] - 1 : ids.shape[1] - 1 + len(gen)].float()
            target = torch.tensor(gen, device=device)[:, None]
            logprob = float(torch.log_softmax(logits, dim=-1).gather(1, target).sum()) if gen else 0.0
            raw = tok.decode([t for t in gen if t not in eos], skip_special_tokens=True)
            record = {
                "id": row["id"],
                "split": row["split"],
                "question": row["question"],
                "main_answer": clean_answer(raw),
                "main_answer_raw": raw,
                "main_answer_logprob": logprob,
                "main_answer_tokens": len(gen),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()


def merge(args: argparse.Namespace) -> None:
    questions = read_jsonl(args.questions)
    if args.limit:
        questions = questions[: args.limit]
    parts_dir = Path(args.parts_dir)
    made: dict[str, dict] = {}
    for part in sorted(parts_dir.glob("*.jsonl")):
        for line in part.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                made.setdefault(row["id"], row)
    missing = [q["id"] for q in questions if q["id"] not in made]
    if missing:
        raise SystemExit(f"[build_inputs] {len(missing)} questions have no main answer yet, e.g. {missing[:3]}")
    out_dir = Path(args.inputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        with (out_dir / f"{split}.jsonl").open("w") as f:
            for q in questions:
                if q["split"] != split:
                    continue
                m = made[q["id"]]
                f.write(json.dumps({
                    "id": q["id"],
                    "question": q["question"],
                    "main_answer": m["main_answer"],
                    "main_answer_logprob": m["main_answer_logprob"],
                    "main_answer_tokens": m["main_answer_tokens"],
                }) + "\n")
    empty = sum(1 for q in questions if not made[q["id"]]["main_answer"])
    print(f"[build_inputs] merged {len(questions)} rows into {out_dir} ({empty} empty answers)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(INPUTS_DIR / "questions.jsonl"))
    parser.add_argument("--model-path", default=str(MODEL_DIR))
    parser.add_argument("--output", default=str(INPUTS_DIR / "_parts" / "main0.jsonl"))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="accepted for the lane runner; always on")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--parts-dir", default=str(INPUTS_DIR / "_parts"))
    parser.add_argument("--inputs-dir", default=str(INPUTS_DIR))
    args = parser.parse_args()
    if args.merge:
        merge(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
