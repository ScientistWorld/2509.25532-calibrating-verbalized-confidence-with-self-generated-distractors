"""Data helpers for the TriviaQA short-form calibration benchmark."""

from __future__ import annotations

import re
import random
import string
from pathlib import Path
from typing import Any

TRIVIAQA_LOCAL = Path(__file__).resolve().parent / "downloads" / "trivia_qa"


def load_triviaqa_validation(limit: int | None = None, sample_seed: int | None = None) -> list[dict[str, Any]]:
    """Load the rc.nocontext validation split from a local HF snapshot."""
    from datasets import load_dataset

    data_files = {"validation": str(TRIVIAQA_LOCAL / "rc.nocontext/validation-00000-of-00001.parquet")}
    ds = load_dataset("parquet", data_files=data_files, split="validation")
    if limit is not None and sample_seed is not None:
        rng = random.Random(sample_seed)
        indices = rng.sample(range(len(ds)), k=min(limit, len(ds)))
    else:
        indices = range(len(ds))
    rows: list[dict[str, Any]] = []
    for i in indices:
        row = ds[int(i)]
        answer = row["answer"]
        aliases = list(answer.get("aliases") or [])
        normalized_aliases = list(answer.get("normalized_aliases") or [])
        value = answer.get("value") or (aliases[0] if aliases else "")
        rows.append(
            {
                "id": row.get("question_id") or str(i),
                "question": row["question"],
                "answer": value,
                "aliases": aliases,
                "normalized_aliases": normalized_aliases,
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def normalize_answer(text: str) -> str:
    """TriviaQA/SQuAD-style answer normalization."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def is_correct(prediction: str, aliases: list[str]) -> bool:
    pred_norm = normalize_answer(prediction)
    if not pred_norm:
        return False
    normalized_aliases = {normalize_answer(alias) for alias in aliases if alias}
    if pred_norm in normalized_aliases:
        return True
    return any(alias and (pred_norm in alias or alias in pred_norm) for alias in normalized_aliases)


def answer_claim(question: str, answer: str) -> str:
    return f'The answer to the question "{question}" is "{answer}".'
