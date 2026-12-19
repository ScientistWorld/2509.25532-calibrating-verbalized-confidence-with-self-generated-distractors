#!/usr/bin/env python
"""Gym construction, step 3: correctness labels for the fixed main answers.

The paper judges TriviaQA answers with Llama-3.1-8B-Instruct (App. B.3).  Here a
row is correct if its normalized answer exactly matches a gold alias, or the
judge's next-token probability of "Yes" (vs "No") exceeds 0.5.  Labels are
computed once, here, and frozen:

* eval/test/labels.jsonl   test rows: answer, gold, label     (hidden test only)
* eval/train/labels.jsonl  train rows: answer, label          (visible)
* data/triviaqa_qwen3_8b/train.jsonl gains gold_answer, aliases, correct
"""

from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JUDGE_DIR = HERE / "_downloads" / "Meta-Llama-3.1-8B-Instruct"
INPUTS = ROOT / "data" / "triviaqa_qwen3_8b"

JUDGE_PROMPT = """You are grading answers to trivia questions.

Question: {question}
Gold answer: {gold}
Other accepted forms of the gold answer: {aliases}
Proposed answer: {answer}

Is the proposed answer correct? It is correct if it names the same entity, value or fact as the gold answer; differences in spelling, formatting or extra correct detail are fine. It is incorrect if it is wrong, names something different, hedges between several options, or is too vague to check. Reply with only "Yes" or "No"."""


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def alias_list(gold: dict, limit: int = 10) -> list[str]:
    out: list[str] = []
    seen = {normalize(gold["gold_answer"])}
    for alias in sorted(gold["aliases"], key=len):
        key = normalize(alias)
        if key and key not in seen:
            seen.add(key)
            out.append(alias)
        if len(out) >= limit:
            break
    return out


def exact_match(answer: str, gold: dict) -> bool:
    pred = normalize(answer)
    if not pred:
        return False
    golds = {normalize(a) for a in [gold["gold_answer"], *gold["aliases"]] if a}
    golds |= {a for a in gold.get("normalized_aliases", []) if a}
    return pred in golds


class Judge:
    def __init__(self, path: Path, device: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.yes = self._single_tokens(["Yes", " Yes", "YES", "yes"])
        self.no = self._single_tokens(["No", " No", "NO", "no"])
        head = self.model.get_output_embeddings()
        self.weight = head.weight[self.yes + self.no].detach().float()

    def _single_tokens(self, variants: list[str]) -> list[int]:
        ids = []
        for v in variants:
            enc = self.tok.encode(v, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        if not ids:
            raise RuntimeError(f"no single-token encoding among {variants}")
        return ids

    def p_yes(self, prompt: str) -> float:
        torch = self.torch
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        with torch.inference_mode():
            # base_model's last_hidden_state is after the final norm, i.e. the lm_head input.
            hidden = self.model.base_model(input_ids=ids).last_hidden_state[0, -1].float()
        logits = self.weight @ hidden
        n_yes = len(self.yes)
        y = torch.logsumexp(logits[:n_yes], 0)
        n = torch.logsumexp(logits[n_yes:], 0)
        return float(torch.sigmoid(y - n))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=str(HERE / "_work" / "gold.jsonl"))
    parser.add_argument("--inputs-dir", default=str(INPUTS))
    parser.add_argument("--judge-path", default=str(JUDGE_DIR))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report-only", default="", help="write judged rows here and nothing else (smoke test)")
    args = parser.parse_args()

    gold = {g["id"]: g for g in read_jsonl(Path(args.gold))}
    inputs_dir = Path(args.inputs_dir)
    splits = {s: read_jsonl(inputs_dir / f"{s}.jsonl") for s in ("train", "test")}
    if args.limit:
        splits = {s: rows[: args.limit] for s, rows in splits.items()}
    judge = Judge(Path(args.judge_path), args.device)

    judged: dict[str, list[dict]] = {}
    for split, rows in splits.items():
        out = []
        for row in rows:
            g = gold[row["id"]]
            answer = row["main_answer"]
            em = exact_match(answer, g)
            if normalize(answer):
                prompt = JUDGE_PROMPT.format(
                    question=row["question"],
                    gold=g["gold_answer"],
                    aliases="; ".join(alias_list(g)) or "(none)",
                    answer=answer,
                )
                p_yes = judge.p_yes(prompt)
            else:
                p_yes = 0.0
            out.append({
                "id": row["id"],
                "question": row["question"],
                "main_answer": answer,
                "gold_answer": g["gold_answer"],
                "aliases": g["aliases"],
                "correct": int(em or p_yes > 0.5),
                "exact_match": int(em),
                "judge_p_yes": p_yes,
            })
        judged[split] = out

    report = {}
    for split, rows in judged.items():
        n = len(rows)
        report[split] = {
            "n": n,
            "accuracy": sum(r["correct"] for r in rows) / max(n, 1),
            "exact_match_rate": sum(r["exact_match"] for r in rows) / max(n, 1),
            "judge_yes_rate": sum(r["judge_p_yes"] > 0.5 for r in rows) / max(n, 1),
            "em_but_judge_no": sum(r["exact_match"] and r["judge_p_yes"] <= 0.5 for r in rows),
        }
    print(json.dumps(report, indent=2))
    if args.report_only:
        write_jsonl(Path(args.report_only), judged["train"] + judged["test"])
        return

    write_jsonl(ROOT / "eval" / "test" / "labels.jsonl", judged["test"])
    write_jsonl(
        ROOT / "eval" / "train" / "labels.jsonl",
        [{"id": r["id"], "main_answer": r["main_answer"], "correct": r["correct"]} for r in judged["train"]],
    )
    by_id = {r["id"]: r for r in judged["train"]}
    train_rows = []
    for row in splits["train"]:
        j = by_id[row["id"]]
        train_rows.append({**row, "gold_answer": j["gold_answer"], "aliases": j["aliases"], "correct": j["correct"]})
    write_jsonl(inputs_dir / "train.jsonl", train_rows)
    (HERE / "_work").mkdir(parents=True, exist_ok=True)
    (HERE / "_work" / "judge_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
