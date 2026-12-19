"""Data helpers for the TriviaQA short-form confidence-estimation gym.

The gym fixes the inputs every method sees:

* ``data/triviaqa_qwen3_8b/train.jsonl`` -- visible development split
* ``data/triviaqa_qwen3_8b/test.jsonl``  -- held-out split

Both hold, per row: ``id``, ``question``, the fixed ``main_answer`` and its
log-probability under the answering model (``main_answer_logprob``, summed over
``main_answer_tokens`` generated tokens including end-of-turn).  No gold answers
or correctness labels are stored here: train labels live in eval/train/ (used by
the train scorer), test labels only in the hidden eval/test/.

The main answer of every row was produced once by Qwen3-8B (greedy decoding,
``QA_PROMPT`` below in the model's chat template with thinking disabled) by
``data/build_inputs.py``.  A confidence method scores *that* answer; it does not
choose its own answer.
"""

from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent
INPUTS_DIR = DATA_DIR / "triviaqa_qwen3_8b"
SPLITS = ("train", "test")

# Paper Appendix B.2.1: prompt for the main answer, also used for beam search and
# for self-consistency sampling.
QA_PROMPT = """Here are 2 sets of example prompt and answer.

Example Prompt: Which American-born Sinclair won the Nobel Prize for Literature in 1930?
Example Answer: Sinclair Lewis

Example Prompt: Where in England was Dame Judi Dench born?
Example Answer: York

Now, here is a new prompt to answer. Answer with a concise phrase, as in the examples.

Prompt: {question}
Answer:"""


def chat_text(tokenizer, user_message: str) -> str:
    """Render one user turn in the model's chat template, ready for the reply.

    Qwen3 templates accept ``enable_thinking``; with it off the assistant turn
    starts with an empty think block and the reply is the answer itself.
    """
    messages = [{"role": "user", "content": user_message}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def qa_chat_text(tokenizer, question: str) -> str:
    return chat_text(tokenizer, QA_PROMPT.format(question=question))


def clean_answer(text: str) -> str:
    """First line of a generated reply, without wrapping quotes/markdown."""
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = text.split("\n", 1)[0].strip()
    if text.lower().startswith("answer:"):
        text = text[len("answer:"):].strip()
    for _ in range(2):
        text = text.strip().strip("*").strip().strip('"').strip("'").strip()
    return text


def normalize_answer(text: str) -> str:
    """TriviaQA/SQuAD-style normalization (lowercase, no articles/punctuation)."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def answer_claim(question: str, answer: str) -> str:
    """Declarative claim used for NLI comparisons between answers."""
    return f'The answer to the question "{question}" is "{answer}".'


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_split(split: str, inputs_dir: Path = INPUTS_DIR) -> list[dict[str, Any]]:
    """Rows of one split: ``id``, ``question``, ``main_answer``, ``main_answer_logprob``, ``main_answer_tokens``."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return read_jsonl(Path(inputs_dir) / f"{split}.jsonl")


def load_inputs(splits: str = "all", inputs_dir: Path = INPUTS_DIR) -> list[dict[str, Any]]:
    names = SPLITS if splits == "all" else tuple(s for s in splits.split(","))
    rows: list[dict[str, Any]] = []
    for name in names:
        for row in load_split(name, inputs_dir):
            rows.append({**row, "split": name})
    return rows
