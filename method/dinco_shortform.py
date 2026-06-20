#!/usr/bin/env python
"""DINCO reproduction for short-form TriviaQA."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

import sys

sys.path.append("/home/user")
from data.triviaqa import answer_claim, is_correct, load_triviaqa_validation  # noqa: E402


QA_PROMPT = """Here are 2 sets of example prompt and answer.

Example Prompt: Which American-born Sinclair won the Nobel Prize for Literature in 1930?
Example Answer: Sinclair Lewis

Example Prompt: Where in England was Dame Judi Dench born?
Example Answer: York

Now, here is a new prompt to answer. Answer with a concise phrase, as in the examples.

Prompt: {question}
Answer:"""

PTRUE_PROMPT = """Below is a question and a candidate answer. Your task is to determine whether the answer is correct or not. Only output "Yes" (correct) or "No" (incorrect).

Question: {question}
Candidate answer: {candidate_answer}
"""

ENTAILMENT_MATCH_THRESHOLD = 0.5


def clean_answer(text: str) -> str:
    text = text.strip()
    for stop in ["\n", "Question:", "Prompt:", "Example"]:
        if stop in text:
            text = text.split(stop, 1)[0]
    return text.strip().strip('"').strip()


class CausalLM:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.yes_ids = self._token_ids_for("Yes")
        self.no_ids = self._token_ids_for("No")

    def _token_ids_for(self, text: str) -> list[int]:
        variants = [text, " " + text, text.lower(), " " + text.lower()]
        ids = []
        for variant in variants:
            encoded = self.tokenizer.encode(variant, add_special_tokens=False)
            if encoded:
                ids.append(encoded[-1])
        return sorted(set(ids))

    @torch.inference_mode()
    def generate_answers(
        self,
        question: str,
        num_return_sequences: int,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float = 1.0,
        num_beams: int | None = None,
        num_beam_groups: int | None = None,
        diversity_penalty: float | None = None,
    ) -> list[str]:
        prompt = QA_PROMPT.format(question=question)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_beams": num_beams or 1,
            "num_return_sequences": num_return_sequences,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if num_beam_groups is not None and num_beam_groups > 1:
            gen_kwargs["num_beam_groups"] = num_beam_groups
            gen_kwargs["diversity_penalty"] = diversity_penalty if diversity_penalty is not None else 0.3
        if do_sample:
            gen_kwargs["temperature"] = temperature
        output = self.model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        answers = []
        seen = set()
        for seq in output:
            answer = clean_answer(self.tokenizer.decode(seq[prompt_len:], skip_special_tokens=True))
            key = answer.lower()
            if answer and key not in seen:
                answers.append(answer)
                seen.add(key)
        return answers

    def generate_beam_answer_pool(
        self,
        question: str,
        needed: int,
        max_new_tokens: int,
        beam_width: int,
        diverse_beam_width: int,
        diverse_beam_groups: int,
        diversity_penalty: float,
    ) -> list[str]:
        """Return top distinct beam answers, with a diverse-beam fallback if ordinary beams collapse."""
        beam_width = max(needed, beam_width)
        answers = self.generate_answers(
            question,
            num_return_sequences=beam_width,
            num_beams=beam_width,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        if len(answers) >= needed or diverse_beam_groups <= 1:
            return answers

        diverse_beam_width = max(needed, diverse_beam_width)
        if diverse_beam_width % diverse_beam_groups != 0:
            diverse_beam_width += diverse_beam_groups - (diverse_beam_width % diverse_beam_groups)
        diverse_answers = self.generate_answers(
            question,
            num_return_sequences=diverse_beam_width,
            num_beams=diverse_beam_width,
            num_beam_groups=diverse_beam_groups,
            diversity_penalty=diversity_penalty,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        seen = {answer.lower() for answer in answers}
        for answer in diverse_answers:
            key = answer.lower()
            if key not in seen:
                answers.append(answer)
                seen.add(key)
        return answers

    @torch.inference_mode()
    def p_true(self, question: str, candidate_answer: str) -> float:
        prompt = PTRUE_PROMPT.format(question=question, candidate_answer=candidate_answer)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        logits = self.model(**inputs).logits[0, -1]
        yes_logit = torch.logsumexp(logits[self.yes_ids], dim=0)
        no_logit = torch.logsumexp(logits[self.no_ids], dim=0)
        probs = torch.softmax(torch.stack([yes_logit, no_logit]), dim=0)
        return float(probs[0].detach().cpu())


class NLI:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = next((i for i, label in id2label.items() if "entail" in label), 0)
        self.contra_idx = next((i for i, label in id2label.items() if "contra" in label), 0)

    @torch.inference_mode()
    def probs(self, premise: str, hypothesis: str) -> tuple[float, float]:
        inputs = self.tokenizer(premise, hypothesis, truncation=True, return_tensors="pt").to(self.device)
        prob = torch.softmax(self.model(**inputs).logits[0], dim=-1)
        return float(prob[self.entail_idx].cpu()), float(prob[self.contra_idx].cpu())


def sc_confidence(nli: NLI, main_claim: str, sampled_claims: list[str]) -> float:
    """Paper SC: proportion of sampled answers semantically equivalent to the main answer."""
    if not sampled_claims:
        return 1.0
    matches = 1.0
    for claim in sampled_claims:
        entail_a, _ = nli.probs(main_claim, claim)
        entail_b, _ = nli.probs(claim, main_claim)
        matches += float(min(entail_a, entail_b) >= ENTAILMENT_MATCH_THRESHOLD)
    return matches / (len(sampled_claims) + 1)


def nvc_confidence(
    nli: NLI,
    main_claim: str,
    main_vc: float,
    distractor_claims: list[str],
    distractor_vcs: list[float],
    use_nli: bool = True,
) -> tuple[float, float, list[dict]]:
    weighted = []
    beta = main_vc
    for claim, vc in zip(distractor_claims, distractor_vcs):
        if use_nli:
            entail_sum = 0.0
            for other in distractor_claims:
                entail, _ = nli.probs(other, claim)
                entail_sum += entail
            w_unique = 1.0 / max(entail_sum, 1e-6)
            _, contra_a = nli.probs(main_claim, claim)
            _, contra_b = nli.probs(claim, main_claim)
            w_contra = (contra_a + contra_b) / 2.0
        else:
            w_unique = 1.0
            w_contra = 1.0
        beta += vc * w_unique * w_contra
        weighted.append({"claim": claim, "vc": vc, "w_unique": w_unique, "w_contra": w_contra})
    beta = max(1.0, beta)
    return main_vc / beta, beta, weighted


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    rows = load_triviaqa_validation(args.limit, sample_seed=args.sample_seed)
    lm = CausalLM(args.model_path)
    nli = NLI(args.nli_model_path)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    done = 0
    mode = "w"
    if args.resume and output.exists():
        done = sum(1 for _ in output.open())
        mode = "a"

    with output.open(mode) as f:
        for row in tqdm(rows[done:], initial=done, total=len(rows)):
            question = row["question"]
            beam_answers = lm.generate_beam_answer_pool(
                question,
                needed=args.distractors + 1,
                max_new_tokens=args.max_new_tokens,
                beam_width=args.beam_width,
                diverse_beam_width=args.diverse_beam_width,
                diverse_beam_groups=args.diverse_beam_groups,
                diversity_penalty=args.diversity_penalty,
            )
            if not beam_answers:
                beam_answers = [""]
            main_answer = beam_answers[0]
            distractors = beam_answers[1 : args.distractors + 1]
            while len(distractors) < args.distractors:
                distractors.append("")

            sampled_answers = lm.generate_answers(
                question,
                num_return_sequences=args.sc_samples,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=1.0,
            )
            main_vc = lm.p_true(question, main_answer)
            distractor_vcs = [lm.p_true(question, answer) if answer else 0.0 for answer in distractors]
            main_claim = answer_claim(question, main_answer)
            distractor_claims = [answer_claim(question, answer) for answer in distractors if answer]
            valid_distractor_vcs = distractor_vcs[: len(distractor_claims)]
            sampled_claims = [answer_claim(question, answer) for answer in sampled_answers if answer]
            sc = sc_confidence(nli, main_claim, sampled_claims)
            nvc, beta, weighted = nvc_confidence(
                nli, main_claim, main_vc, distractor_claims, valid_distractor_vcs, use_nli=True
            )
            nvc_no_nli, beta_no_nli, _ = nvc_confidence(
                nli, main_claim, main_vc, distractor_claims, valid_distractor_vcs, use_nli=False
            )
            record = {
                "id": row["id"],
                "question": question,
                "gold_answer": row["answer"],
                "aliases": row["aliases"],
                "main_answer": main_answer,
                "correct": is_correct(main_answer, row["aliases"]),
                "vc_confidence": main_vc,
                "sc_confidence": sc,
                "nvc_confidence": nvc,
                "dinco_confidence": 0.5 * sc + 0.5 * nvc,
                "nvc_no_nli_confidence": nvc_no_nli,
                "dinco_no_nli_confidence": 0.5 * sc + 0.5 * nvc_no_nli,
                "beta": beta,
                "beta_no_nli": beta_no_nli,
                "distractors": weighted,
                "num_distractors": len(distractor_claims),
                "sampled_answers": sampled_answers,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/home/user/data/downloads/models/Qwen3-1.7B")
    parser.add_argument("--nli-model-path", default="/home/user/data/downloads/models/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--output", default="/home/user/checkpoints/dinco/triviaqa_outputs.jsonl")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--distractors", type=int, default=5)
    parser.add_argument("--sc-samples", type=int, default=5)
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--diverse-beam-width", type=int, default=20)
    parser.add_argument("--diverse-beam-groups", type=int, default=5)
    parser.add_argument("--diversity-penalty", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--sample-seed", type=int, default=13)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
