#!/usr/bin/env python
"""Gym construction, step 1: sample the train/test questions from TriviaQA.

Reads the public TriviaQA rc.nocontext validation parquet (fetched by
eval/test/build/fetch.sh into eval/test/build/_downloads/, gitignored) and writes

* data/triviaqa_qwen3_8b/questions.jsonl   id, split, question  (no answers)
* eval/test/build/_work/gold.jsonl         id, split, question, gold answer, aliases

Gold answers of the test split only ever reach eval/test/ (labels.jsonl, written
by judge.py); the train split's gold answers are published in data/ by judge.py.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARQUET = HERE / "_downloads" / "trivia_qa" / "rc.nocontext" / "validation-00000-of-00001.parquet"
EXCLUDED = HERE / "excluded_ids.txt"
WORK = HERE / "_work"
QUESTIONS_OUT = ROOT / "data" / "triviaqa_qwen3_8b" / "questions.jsonl"

SEED = 2509
N_TRAIN = 500
N_TEST = 1500


def _norm_q(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def main() -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(PARQUET, columns=["question_id", "question", "answer"]).to_pylist()
    excluded = {
        line.strip()
        for line in EXCLUDED.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    pool = []
    seen_ids: set[str] = set()
    seen_q: set[str] = set()
    for row in table:
        qid = str(row["question_id"])
        nq = _norm_q(row["question"])
        if qid in seen_ids or nq in seen_q:
            continue
        seen_ids.add(qid)
        seen_q.add(nq)
        if qid in excluded:
            continue
        answer = row["answer"] or {}
        aliases = [a for a in (answer.get("aliases") or []) if a]
        value = answer.get("value") or (aliases[0] if aliases else "")
        if not value:
            continue
        pool.append(
            {
                "id": qid,
                "question": row["question"].strip(),
                "gold_answer": value,
                "aliases": aliases,
                "normalized_aliases": [a for a in (answer.get("normalized_aliases") or []) if a],
            }
        )
    pool.sort(key=lambda r: r["id"])
    rng = random.Random(SEED)
    chosen = rng.sample(pool, N_TRAIN + N_TEST)
    splits = ["train"] * N_TRAIN + ["test"] * N_TEST

    QUESTIONS_OUT.parent.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with QUESTIONS_OUT.open("w") as fq, (WORK / "gold.jsonl").open("w") as fg:
        for row, split in zip(chosen, splits):
            fq.write(json.dumps({"id": row["id"], "split": split, "question": row["question"]}) + "\n")
            fg.write(json.dumps({**row, "split": split}) + "\n")
    print(
        f"pool={len(pool)} (after de-duplication and {len(excluded)} excluded ids); "
        f"wrote {N_TRAIN} train + {N_TEST} test questions to {QUESTIONS_OUT}"
    )


if __name__ == "__main__":
    main()
