# Evaluation

## Data

- `data/triviaqa_qwen3_8b/train.jsonl` (500 rows, visible) and `data/triviaqa_qwen3_8b/test.jsonl` (1500 rows, held out). Each row has `id`, `question`, the fixed `main_answer`, and `main_answer_logprob` / `main_answer_tokens` (log-probability of the generated answer tokens, end-of-turn included, under the answering model).
- Questions are a seeded random sample of TriviaQA `rc.nocontext` validation, de-duplicated by id and by question text.
- The fixed answers come from Qwen3-8B, greedy decoding, the paper's few-shot QA prompt (`data/triviaqa.py:QA_PROMPT`) in the chat template with thinking disabled, at most 32 new tokens, first line kept.
- Labels: an answer is correct if, after normalization, it exactly matches a TriviaQA gold alias, or if Llama-3.1-8B-Instruct (the paper's judge) says it is correct given the gold answer. Train labels and gold answers are in `eval/train/labels.jsonl`; test labels exist only in the hidden `eval/test/`.

## Artifact Contract

A method writes `checkpoints/<method>/confidences.jsonl`, one JSON object per question:

```json
{"id": "sfq_8316", "confidence": 0.53}
```

- One row for every `id` in `train.jsonl` and `test.jsonl` (extra fields, such as `main_answer` or diagnostics, are allowed; rows with unknown ids are ignored).
- `confidence` must be a finite number in [0, 1]. If `main_answer` is present it must equal the fixed answer.
- A missing, duplicated or invalid row, an unreadable file, or a different answer scores the method as failed: the worst value in every metric.
- The scored slot is `checkpoints/dinco/` (the key `scoring/reference.json` compares against). Every other directory on disk is scored as well, under its directory name; directories named after the baselines (`vc`, `sc`, `nvc`, `msp`) are ignored.

## Scoring

- `scripts/evaluate_train.sh` → `scoring/scores_train.json` (visible split); `scripts/evaluate.sh` writes the same to `scoring/scores.json`.
- `scripts/evaluate_test.sh` (hidden test) → `scoring/scores_test.json`. It takes no arguments, deletes any old score file first, scores every artifact on disk, and only reads per-row confidences; every number is recomputed from them.
- Baselines are fixed by the gym and scored next to every method: `vc` (verbalized P(True) of the answer), `sc` (self-consistency with 10 samples), `nvc` (the paper's normalized verbalized confidence with 10 alternatives), `msp` (sequence probability of the answer).

## Metrics

| metric | direction | rank weight | meaning |
|---|---|---|---|
| `ece` | lower | 1.0 | expected calibration error, 10 equal-width bins ((k-1)/10, k/10], first bin includes 0 |
| `brier` | lower | 0.8 | mean squared error between confidence and correctness |
| `auc` | higher | 0.8 | AUROC, ties count 1/2 |
| `delta001` | higher | 0.2 | share of question pairs whose confidences differ by more than 0.001 (constraint against saturated, collapsed scores; paper Table 4) |
| `delta0`, `log_loss`, `top_half_error` | — | 0 | diagnostics |

The hidden test is the same computation on 1500 held-out questions of the same distribution.
