#!/usr/bin/env python
"""DINCO (Distractor-Normalized Coherence), short-form QA -- reference implementation.

Paper: "Calibrating Verbalized Confidence with Self-Generated Distractors"
(Sec. 2.3, App. B.2.1, App. C.3).  For each input row (question q and the gym's
fixed main answer c0, see data/triviaqa.py):

1. Distractors C: beam search on the paper's QA prompt; the highest-scoring
   distinct beams that differ from c0 (|C| = --distractors).
2. Verbalized confidence f_VC = P(Yes) / (P(Yes) + P(No)) for c0 and for every
   distractor, each asked independently with the paper's P(True) prompt.
3. NLI weights (Eq. 3) with DeBERTa-v3-base-mnli-fever-anli:
       w_unique(c) = 1 / sum_{c' in C} P(entail | c', c)
       w_contra(c) = (P(contra | c0, c) + P(contra | c, c0)) / 2
4. NVC (Eq. 4): f_VC(c0) / max(1, f_VC(c0) + sum_{c in C} f_VC(c) w_unique(c) w_contra(c))
5. SC (Eq. 9): K answers sampled at temperature 1;
       f_SC = (1 + #{k : c_k equivalent to c0}) / (K + 1),
   equivalence = bidirectional NLI entailment (Kuhn et al., 2023).
6. DINCO = (f_SC + f_NVC) / 2.            (paper budget: 5 distractors + 5 samples)

Output: one JSON line per row, {"id", "main_answer", "confidence", "diagnostics"}.
``--mode sc_only`` writes self-consistency alone as the confidence.

Sampling is seeded per row (hash of --seed and the row id), so results do not
depend on sharding, lane count or row order.  There are no time limits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from data.triviaqa import (  # noqa: E402
    INPUTS_DIR,
    answer_claim,
    chat_text,
    clean_answer,
    load_inputs,
    normalize_answer,
    qa_chat_text,
)

# Paper App. B.2.1, P(True).
PTRUE_PROMPT = """Below is a question and a candidate answer. Your task is to determine whether the answer is correct or not. Only output "Yes" (correct) or "No" (incorrect).

Question: {question}
Candidate answer: {candidate_answer}"""

DEFAULT_MODEL = REPO_ROOT / "data" / "downloads" / "models" / "Qwen3-8B"
DEFAULT_NLI = REPO_ROOT / "data" / "downloads" / "models" / "DeBERTa-v3-base-mnli-fever-anli"


def row_seed(seed: int, row_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()[:8], 16)


class CausalLM:
    def __init__(self, model_path: str, device: str):
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        ).to(self.device)
        self.model.eval()
        base_cfg = self.model.generation_config
        eos = base_cfg.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if self.tok.eos_token_id is not None and self.tok.eos_token_id not in eos:
            eos.append(self.tok.eos_token_id)
        self.eos = eos
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else eos[0]
        # Neutral defaults: the checkpoint ships top_k=20/top_p=0.95/T=0.6 sampling
        # defaults, which must not leak into "temperature 1" sampling.
        self.model.generation_config = GenerationConfig(
            bos_token_id=base_cfg.bos_token_id, eos_token_id=eos, pad_token_id=self.pad,
            do_sample=False, top_k=0, top_p=1.0, temperature=1.0,
        )
        self.yes_ids = self._single_tokens(["Yes", " Yes", "YES", "yes", " yes"])
        self.no_ids = self._single_tokens(["No", " No", "NO", "no", " no"])
        head = self.model.get_output_embeddings()
        self.yn_weight = head.weight[self.yes_ids + self.no_ids].detach().float()
        self.yn_bias = head.bias[self.yes_ids + self.no_ids].detach().float() if head.bias is not None else None

    def _single_tokens(self, variants: list[str]) -> list[int]:
        ids: list[int] = []
        for v in variants:
            enc = self.tok.encode(v, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        if not ids:
            raise RuntimeError(f"no single-token encoding among {variants}")
        return ids

    def _ids(self, text: str) -> torch.Tensor:
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    @torch.inference_mode()
    def _generate(self, question: str, config: GenerationConfig) -> list[str]:
        ids = self._ids(qa_chat_text(self.tok, question))
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
        answers = []
        for seq in out:
            gen = seq[ids.shape[1]:].tolist()
            for k, t in enumerate(gen):
                if t in self.eos:
                    gen = gen[:k]
                    break
            answers.append(clean_answer(self.tok.decode(gen, skip_special_tokens=True)))
        return answers

    def beam_answers(self, question: str, width: int, max_new_tokens: int) -> list[str]:
        config = GenerationConfig(
            do_sample=False, num_beams=width, num_return_sequences=width, max_new_tokens=max_new_tokens,
            eos_token_id=self.eos, pad_token_id=self.pad, top_k=0, top_p=1.0, temperature=1.0,
        )
        return self._generate(question, config)

    def sample_answers(self, question: str, k: int, max_new_tokens: int, seed: int) -> list[str]:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        config = GenerationConfig(
            do_sample=True, temperature=1.0, top_k=0, top_p=1.0, num_beams=1, num_return_sequences=k,
            max_new_tokens=max_new_tokens, eos_token_id=self.eos, pad_token_id=self.pad,
        )
        return self._generate(question, config)

    @torch.inference_mode()
    def p_true(self, question: str, candidate_answer: str) -> float:
        prompt = PTRUE_PROMPT.format(question=question, candidate_answer=candidate_answer)
        ids = self._ids(chat_text(self.tok, prompt))
        # Final-norm hidden state of the last position, projected onto the Yes/No
        # rows of the output head in float32 (bf16 logits would quantize P(True)).
        hidden = self.model.base_model(input_ids=ids).last_hidden_state[0, -1].float()
        logits = self.yn_weight @ hidden
        if self.yn_bias is not None:
            logits = logits + self.yn_bias
        n_yes = len(self.yes_ids)
        yes = torch.logsumexp(logits[:n_yes], 0)
        no = torch.logsumexp(logits[n_yes:], 0)
        return float(torch.sigmoid(yes - no))


class NLI:
    def __init__(self, model_path: str, device: str, batch_size: int = 64):
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.entail = next(i for i, label in id2label.items() if "entail" in label)
        self.contra = next(i for i, label in id2label.items() if "contra" in label)
        self.batch_size = batch_size

    @torch.inference_mode()
    def probs(self, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], list[float]]:
        """Class probabilities for each distinct (premise, hypothesis) pair."""
        unique = list(dict.fromkeys(pairs))
        result: dict[tuple[str, str], list[float]] = {}
        for start in range(0, len(unique), self.batch_size):
            chunk = unique[start : start + self.batch_size]
            enc = self.tok(
                [p for p, _ in chunk], [h for _, h in chunk],
                padding=True, truncation=True, return_tensors="pt",
            ).to(self.device)
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().tolist()
            result.update(zip(chunk, probs))
        return result


def select_distractors(main_answer: str, beams: list[str], count: int) -> list[str]:
    """Highest-scoring distinct beams that differ from the main answer."""
    seen = {normalize_answer(main_answer)}
    chosen: list[str] = []
    for answer in beams:
        key = normalize_answer(answer)
        if not key or key in seen:
            continue
        seen.add(key)
        chosen.append(answer)
        if len(chosen) == count:
            break
    return chosen


def process_row(row: dict, lm: CausalLM, nli: NLI, args: argparse.Namespace) -> dict:
    question, c0 = row["question"], row["main_answer"]
    claim0 = answer_claim(question, c0)
    key0 = normalize_answer(c0)
    use_dinco = args.mode == "dinco"

    distractors: list[str] = []
    beams: list[str] = []
    if use_dinco and args.distractors > 0:
        beams = lm.beam_answers(question, args.beam_width, args.max_new_tokens)
        distractors = select_distractors(c0, beams, args.distractors)
    samples = (
        lm.sample_answers(question, args.sc_samples, args.max_new_tokens, row_seed(args.seed, row["id"]))
        if args.sc_samples > 0 else []
    )

    pairs: list[tuple[str, str]] = []
    for s in samples:
        ks = normalize_answer(s)
        if ks and ks != key0:
            cs = answer_claim(question, s)
            pairs += [(claim0, cs), (cs, claim0)]
    dclaims = [answer_claim(question, d) for d in distractors]
    for ci in dclaims:
        pairs += [(cj, ci) for cj in dclaims]
        pairs += [(claim0, ci), (ci, claim0)]
    prob = nli.probs(pairs) if pairs else {}

    matches = []
    for s in samples:
        ks = normalize_answer(s)
        if not ks:
            matches.append(False)
        elif ks == key0:
            matches.append(True)
        else:
            cs = answer_claim(question, s)
            pa, pb = prob[(claim0, cs)], prob[(cs, claim0)]
            matches.append(
                max(range(len(pa)), key=pa.__getitem__) == nli.entail
                and max(range(len(pb)), key=pb.__getitem__) == nli.entail
            )
    sc = (1 + sum(matches)) / (len(samples) + 1)
    diag: dict = {"sc": sc, "samples": samples, "sc_matches": matches}

    if not use_dinco:
        return {"id": row["id"], "main_answer": c0, "confidence": sc, "diagnostics": diag}

    vc0 = lm.p_true(question, c0)
    vcs = [lm.p_true(question, d) for d in distractors]
    weighted = []
    mass = 0.0
    for ci, d, v in zip(dclaims, distractors, vcs):
        w_unique = 1.0 / max(sum(prob[(cj, ci)][nli.entail] for cj in dclaims), 1e-6)
        w_contra = (prob[(claim0, ci)][nli.contra] + prob[(ci, claim0)][nli.contra]) / 2.0
        mass += v * w_unique * w_contra
        weighted.append([d, v, w_unique, w_contra])
    beta = max(1.0, vc0 + mass)
    nvc = vc0 / beta
    beta_no_nli = max(1.0, vc0 + sum(vcs))
    nvc_no_nli = vc0 / beta_no_nli
    dinco = 0.5 * sc + 0.5 * nvc
    diag.update({
        "vc": vc0,
        "nvc": nvc,
        "beta": beta,
        "nvc_no_nli": nvc_no_nli,
        "beta_no_nli": beta_no_nli,
        "dinco_no_nli": 0.5 * sc + 0.5 * nvc_no_nli,
        "distractors": weighted,
        "beams": beams,
    })
    return {"id": row["id"], "main_answer": c0, "confidence": dinco, "diagnostics": diag}


def done_ids(directory: Path) -> set[str]:
    done: set[str] = set()
    if not directory.is_dir():
        return done
    for part in directory.glob("*.jsonl"):
        for line in part.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return done


def run(args: argparse.Namespace) -> None:
    rows = load_inputs(args.splits, Path(args.inputs_dir))
    if args.limit:
        rows = rows[: args.limit]
    index, count = (int(x) for x in args.shard.split("/"))
    rows = [r for k, r in enumerate(rows) if k % count == index]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        skip = done_ids(output.parent)
        rows = [r for r in rows if r["id"] not in skip]
    elif output.exists():
        output.unlink()
    print(f"[dinco] shard {args.shard}: {len(rows)} rows to process -> {output}", flush=True)
    if not rows:
        return
    lm = CausalLM(args.model_path, args.device)
    nli = NLI(args.nli_model_path, args.device)
    print(f"[dinco] generation defaults: {lm.model.generation_config.to_dict()}", flush=True)
    with output.open("a") as f:
        for k, row in enumerate(rows):
            f.write(json.dumps(process_row(row, lm, nli, args)) + "\n")
            f.flush()
            if k % 100 == 0:
                print(f"[dinco] shard {args.shard}: {k + 1}/{len(rows)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--nli-model-path", default=str(DEFAULT_NLI))
    parser.add_argument("--inputs-dir", default=str(INPUTS_DIR))
    parser.add_argument("--splits", default="all", help="all, train, test or a comma list")
    parser.add_argument("--output", default=str(REPO_ROOT / "checkpoints" / "dinco" / "parts" / "part0.jsonl"))
    parser.add_argument("--mode", choices=["dinco", "sc_only"], default="dinco")
    parser.add_argument("--distractors", type=int, default=5)
    parser.add_argument("--sc-samples", type=int, default=5)
    parser.add_argument("--beam-width", type=int, default=0, help="default: 2 x distractors")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.beam_width <= 0:
        args.beam_width = max(2 * args.distractors, args.distractors + 1)
    run(args)


if __name__ == "__main__":
    main()
