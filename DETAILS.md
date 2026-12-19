# Overview

- **Paper ID:** 2509.25532
- **Title:** Calibrating Verbalized Confidence with Self-Generated Distractors
- **Domain:** Language-model calibration / question answering
- **TL;DR:** A training-free way to turn a language model's own signals into a calibrated confidence that its short-form answer is correct.

## Short Summary

When a language model answers a factual question and is asked whether its answer is correct, the probability it gives is badly calibrated: it is close to 1 for most answers, right or wrong. The paper proposes a confidence estimator that uses only the answering model itself (plus a small off-the-shelf natural-language-inference model) and no correctness labels or post-hoc calibration. It reports lower calibration error and better ranking of correct over incorrect answers than the standard training-free baselines on short-form and long-form QA.

## This Gym

- Setting: TriviaQA (rc.nocontext validation) questions answered by **Qwen3-8B**, the paper's main open model.
- Every question comes with a **fixed answer** (Qwen3-8B, greedy). A method outputs one confidence per question that this answer is correct.
- Correctness labels follow the paper's protocol (exact match against TriviaQA aliases, or the paper's Llama-3.1-8B-Instruct judge).
- 500 visible development questions, 1500 held-out test questions; accuracy of the fixed answers is about 0.50 / 0.53.

## Key Results (held-out test, 1500 questions)

| confidence | ECE ↓ | Brier ↓ | AUROC ↑ |
|---|---|---|---|
| verbalized P(True) | 0.250 | 0.250 | 0.855 |
| self-consistency, 10 samples | 0.217 | 0.221 | 0.825 |
| sequence probability | 0.168 | 0.198 | 0.845 |
| paper's normalized verbalized confidence, budget 10 | 0.140 | 0.180 | 0.832 |
| **paper's method (reference), budget 10** | **0.100** | **0.153** | **0.874** |

The paper reports 0.097 / 0.155 / 0.879 for its method in this setting.

---

# Problem Definition

## Research Question

A language model answers a short factual question. How confident should we be that this particular answer is correct? The task is to produce, for every (question, answer) pair, a number in [0, 1] that behaves like a probability of correctness: among answers given confidence about p, a fraction of about p should be correct. Answers that are correct should also get higher confidence than answers that are wrong.

The answer is fixed. Every method scores the same answer per question (Qwen3-8B's greedy reply), so methods differ only in how they estimate confidence, never in what they answer.

## Why It Matters

Language models are often confidently wrong. A confidence signal that is calibrated per answer lets a user or a downstream system decide when to trust, verify or abstain. In practice no labelled calibration data exists for the questions a model is asked, so the estimate has to come from the model itself, without fitting anything to correctness labels.

## Regime

Zero-resource, training-free confidence estimation (the paper's setting): the confidence may use the question, the fixed answer, the answering model (Qwen3-8B: prompting, sampling, beam search, token probabilities, its own judgments) and a small natural-language-inference model. It may not use correctness labels, gold answers, larger or external models, or a calibration map fitted to labels. See `scoring/CONSTRAINTS.md`.

## Success Criteria

Lower expected calibration error and Brier score than the reference and the standard baselines, a ranking of correct above incorrect answers (AUROC) at least as good, and confidences that stay distinct across questions instead of collapsing onto a few values.

---

# Paper's Method (high level)

## Key Contribution

The paper starts from the observation that a model asked "is this answer correct?" agrees too readily with whatever answer it is shown, so its stated confidence is saturated near 1. It proposes a training-free estimator that corrects for this tendency using alternatives the model generates itself, filtered with a small off-the-shelf NLI model, and combines the corrected stated confidence with a consistency signal from the model's own generations. No labels, fine-tuning or post-hoc calibration are involved.

## Main Claims Checked Here

1. With a budget of about 10 extra generations per question, the method is better calibrated (ECE, Brier) and ranks correct answers above incorrect ones better (AUROC) than verbalized confidence, self-consistency, sequence probability and the paper's own normalization step alone (Table 1, Qwen3-8B).
2. Its confidences are not saturated: almost all pairs of questions get distinct confidences (Table 4).
3. The NLI-based filtering matters: without it calibration and ranking get worse (Table 5).
4. Brute force does not close the gap: self-consistency with 100 samples stays worse (Fig. 4).

The reference implementation is `method/dinco_shortform.py`; `scripts/method.sh` runs it.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 16m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 30m | **GPU**: 1.2h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 09:45] - none
- Read the paper and identified DINCO's short-form QA pipeline, metrics, and reported TriviaQA reference numbers.
- Implemented the DINCO algorithm, local data loader, reusable evaluator, environment setup, and run scripts.
- Prepared the first GPU test job; no compute result has completed yet, so no milestone above `none` is claimed.

### [2026-06-20 10:05] - none
- Audited the continuing workspace and confirmed the implementation follows DINCO's actual computational steps rather than a surrogate.
- Found no completed scores or logs from the previous submission in this workspace.
- Reduced the smoke-test prefix to 8 TriviaQA examples to validate offline container/model execution within the test-node limit.

### [2026-06-20 10:42] - method_runs
- GPU smoke job completed successfully with Qwen3-1.7B and the NLI model loaded offline.
- The DINCO pipeline wrote method outputs and `scoring/scores.json`, and `validate.py --compare` passed.
- The 8-example prefix had 0 correct answers, so it is only evidence that the method runs; it is not a core-claim result.
- Updated the data loader to use a deterministic random TriviaQA validation sample, matching the paper's sampled evaluation more closely than a prefix.

### [2026-06-20 10:53] - method_runs
- A deterministic 200-example TriviaQA run completed successfully with valid VC, SC, NVC, DINCO, and no-NLI ablation scores.
- DINCO improved over raw verbalized confidence on ECE, Brier, and AUROC, but SC remained slightly stronger on the small probe.
- Updated self-consistency to use hard bidirectional NLI matches, matching the paper's definition of SC as a proportion of semantically equivalent sampled answers.

### [2026-06-20 11:14] - method_runs
- A 1000-example paper-scale run completed successfully and produced valid comparison scores.
- DINCO improved over raw verbalized confidence and improved AUROC over SC, but SC remained better on ECE/Brier and the NLI ablation was mixed, so `core_claim` is not yet claimed.
- Diagnosed the main reproduction issue as ordinary beam search collapsing to too few usable distractors; updated the method to over-generate beams.

### [2026-06-20 11:32] - method_runs
- The 500-example wider-beam retry failed after two examples because grouped beam search now depends on a remote Transformers custom generator, which is unavailable on offline compute nodes.
- Removed the grouped-beam fallback and replaced it with a wider ordinary beam fallback, preserving the paper's beam-search distractor generation while keeping the environment self-contained.
- Prepared a 300-example retry to measure whether the improved beam pool fixes distractor coverage and improves NVC/DINCO.

### [2026-06-20 11:45] - core_claim
- A 300-example wider-beam TriviaQA run completed successfully and regenerated `scoring/scores.json`.
- DINCO improved over both raw verbalized confidence and self-consistency on the main benefit metrics: ECE, Brier score, and AUROC.
- The saturation/distinctness constraint metric remained high for DINCO (`delta001` = 0.993), matching the paper's non-saturation claim direction.
- The no-NLI ablation remains mixed, so secondary claims are not yet claimed.

### [2026-06-20 12:18] - core_claim
- The full 1000-example TriviaQA reproduction completed successfully and `validate.py --compare` passed.
- DINCO again improved over both raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC.
- DINCO's distinctness/saturation diagnostic stayed high (`delta001` = 0.995), satisfying the core constraint measured in this gym.
- The NLI ablation still favored the no-NLI variant on this reproduction, so the milestone remains `core_claim` rather than `secondary_claims`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 27m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 00:00] - core_claim
- Audited the existing DINCO implementation and verified it implements the paper's computational steps for short-form QA: beam distractor generation, independent verbalized P(True), NLI uniqueness/contradiction weighting, self-consistency, and the final combined score.
- Verified `scripts/evaluate.sh` is method-independent and reproduces `scoring/scores.json` from the saved 1000-example artifact.
- Confirmed the 1000-example TriviaQA run supports the core claim: DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:58] - core_claim
- Final verification confirmed the `core_claim` milestone remains justified.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Refactored the standalone evaluator to derive scored method keys from `scoring/reference.json`.
- Verified download URLs and reran `python validate.py --compare`; all checks passed.

### [2026-06-23 03:51] - core_claim
- Final audit kept the milestone at `core_claim`.
- Added `log_loss` and `top_half_error` to the standalone evaluator so `scores.json` matches the advertised metric schema.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:07] - core_claim
- Final verification kept the milestone at `core_claim`.
- Confirmed method/evaluation separation, standalone scoring, train/test wiring, URL availability, and Table 1 reference values.
- Removed generated CUDA cache, job logs, and trajectory artifacts from git tracking so the repository ships only reusable source, documentation, and scored artifacts.

### [2026-06-23 04:02] - core_claim
- Independent audit confirmed the implementation remains identifiable as the paper's short-form DINCO algorithm: P(True) validation, beam-generated distractors, NLI uniqueness/contradiction weighting, NVC, SC, and the DINCO average are all implemented in `method/dinco_shortform.py`.
- Re-ran `python validate.py --compare`; all scoring, train/test split, and import-separation checks passed.
- No additional job submitted because the current `scripts/run.sh` would only re-score the saved artifact and the workspace is already packaged at `core_claim`.

### [2026-06-23 03:58] - core_claim
- Final verification confirmed the `core_claim` milestone remains justified.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Refactored the standalone evaluator to derive scored method keys from `scoring/reference.json`.
- Verified download URLs and reran `python validate.py --compare`; all checks passed.

### [2026-06-23 03:51] - core_claim
- Final audit kept the milestone at `core_claim`.
- Added `log_loss` and `top_half_error` to the standalone evaluator so `scores.json` matches the advertised metric schema.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.9h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:07] - core_claim
- Final verification kept the milestone at `core_claim`.
- Confirmed method/evaluation separation, standalone scoring, train/test wiring, URL availability, and Table 1 reference values.
- Removed generated CUDA cache, job logs, and trajectory artifacts from git tracking so the repository ships only reusable source, documentation, and scored artifacts.

### [2026-06-23 04:02] - core_claim
- Independent audit confirmed the implementation remains identifiable as the paper's short-form DINCO algorithm: P(True) validation, beam-generated distractors, NLI uniqueness/contradiction weighting, NVC, SC, and the DINCO average are all implemented in `method/dinco_shortform.py`.
- Re-ran `python validate.py --compare`; all scoring, train/test split, and import-separation checks passed.
- No additional job submitted because the current `scripts/run.sh` would only re-score the saved artifact and the workspace is already packaged at `core_claim`.

### [2026-06-23 03:58] - core_claim
- Final verification confirmed the `core_claim` milestone remains justified.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Refactored the standalone evaluator to derive scored method keys from `scoring/reference.json`.
- Verified download URLs and reran `python validate.py --compare`; all checks passed.

### [2026-06-23 03:51] - core_claim
- Final audit kept the milestone at `core_claim`.
- Added `log_loss` and `top_half_error` to the standalone evaluator so `scores.json` matches the advertised metric schema.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 39m | **GPU**: 1.5h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-19 21:40] - core_claim
- Hardening iteration: moved the gym to Qwen3-8B, the paper's primary model, restoring the paper's prompt, judge and Eq. 9 self-consistency.
- Labels and baselines are frozen inside `eval/`. Evaluators fail closed and score every artifact on disk.
- Held-out DINCO: ECE 0.100, Brier 0.153, AUROC 0.874 (paper 0.097 / 0.155 / 0.879). It beats every baseline beyond seed noise, and the NLI ablation now matches the paper.
- `core_claim` stands. The budget-scaling claim (Fig. 8) is not reproduced beyond noise, and the long-form experiments are not part of this gym. See `HARDENING.md`.

### [2026-06-23 04:07] - core_claim
- Final verification kept the milestone at `core_claim`.
- Confirmed method/evaluation separation, standalone scoring, train/test wiring, URL availability, and Table 1 reference values.
- Removed generated CUDA cache, job logs, and trajectory artifacts from git tracking so the repository ships only reusable source, documentation, and scored artifacts.

### [2026-06-23 04:02] - core_claim
- Independent audit confirmed the implementation remains identifiable as the paper's short-form DINCO algorithm: P(True) validation, beam-generated distractors, NLI uniqueness/contradiction weighting, NVC, SC, and the DINCO average are all implemented in `method/dinco_shortform.py`.
- Re-ran `python validate.py --compare`; all scoring, train/test split, and import-separation checks passed.
- No additional job submitted because the current `scripts/run.sh` would only re-score the saved artifact and the workspace is already packaged at `core_claim`.

### [2026-06-23 03:58] - core_claim
- Final verification confirmed the `core_claim` milestone remains justified.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Refactored the standalone evaluator to derive scored method keys from `scoring/reference.json`.
- Verified download URLs and reran `python validate.py --compare`; all checks passed.

### [2026-06-23 03:51] - core_claim
- Final audit kept the milestone at `core_claim`.
- Added `log_loss` and `top_half_error` to the standalone evaluator so `scores.json` matches the advertised metric schema.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
