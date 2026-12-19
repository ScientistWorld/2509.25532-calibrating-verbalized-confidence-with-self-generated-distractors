# Overview

- **Paper ID:** 2509.25532
- **Title:** Calibrating Verbalized Confidence with Self-Generated Distractors
- **Domain:** Language model calibration / question answering
- **TL;DR:** DINCO calibrates a language model's stated confidence by normalizing it against confidence assigned to self-generated alternative answers.

## Short Summary

The paper studies confidence estimation for generated answers, focusing on cases where a language model can verbalize whether its own answer is correct but tends to be overconfident. DINCO generates distractor answers for the same question, scores their verbalized confidence, filters them with semantic entailment and contradiction checks, and normalizes the main answer's confidence by the resulting competing confidence mass. It then averages this normalized confidence with a self-consistency estimate. The reported experiments show improved calibration error, Brier score, and AUROC on short-form QA and long-form factuality settings.

## Key Results

- On TriviaQA with Qwen3-1.7B, the paper reports substantially lower ECE for DINCO than raw verbalized confidence.
- The NLI-weighted ablation is a secondary claim in the paper; this workspace documents it as not reproduced in the current Qwen3-1.7B run.

---

# Problem Definition

## Research Question

Large language models can answer short factual questions while expressing confidence in those answers. The problem is to estimate whether an individual generated answer is correct using only the question, the model's generated text, and model-accessible uncertainty signals, then produce a scalar confidence score that is well calibrated against actual correctness.

## Why It Matters

Poor confidence estimates make generated answers hard to trust: overconfident wrong answers are especially costly, while underconfident correct answers reduce usefulness. A good solution should identify uncertainty on a per-answer basis without relying on ground-truth labels at inference time.

## Success Criteria

A successful system should assign higher confidence to correct answers than incorrect answers and should be calibrated: among examples assigned a confidence near `p`, roughly a fraction `p` should be correct. Evaluation is on short-form open-domain question answering, where generated answers are marked correct against accepted aliases and confidence quality is measured by calibration and ranking metrics.

---

# Paper's Method

## Key Contribution

The paper proposes DINCO, a confidence estimator that calibrates a model's verbalized confidence by comparing the chosen answer against self-generated distractor answers and by combining the result with self-consistency.

## Approach

For each question, the language model generates a main short-form answer. The model is then prompted to judge whether that candidate answer is correct, and the probability assigned to "Yes" gives the raw verbalized confidence.

DINCO asks the same model to generate multiple alternative answers for the same question. Each alternative receives its own verbalized confidence. A natural-language inference model compares alternatives with each other and with the main answer. The method downweights duplicate alternatives and alternatives that are not semantically contradictory to the main answer. The normalized verbalized confidence is the main answer's verbalized confidence divided by the main answer plus the weighted distractor confidence mass, with a denominator floor of 1.

The method also estimates self-consistency by sampling additional answers and measuring semantic agreement with the main answer. The final DINCO confidence is the average of normalized verbalized confidence and self-consistency.

## Main Claims

The primary claim is that DINCO improves confidence calibration for short-form QA compared with raw verbalized confidence and self-consistency alone. The key secondary claim is that the semantic filtering over generated alternatives is necessary: removing the NLI-based duplicate and contradiction weighting worsens calibration and ranking.

---

# Evaluation

## Metrics

The primary metrics are expected calibration error, Brier score, and AUROC.

Expected calibration error uses 10 equal-width confidence bins on `[0, 1]`. For each bin, it measures the absolute gap between mean confidence and empirical accuracy, weighted by the number of examples in the bin. Lower is better.

Brier score is the mean squared error between confidence and the binary correctness label. Lower is better.

AUROC measures whether confidence ranks correct answers above incorrect answers. Higher is better.

The evaluator also reports the paper's saturation diagnostics `delta0` and `delta001`: the proportion of example pairs whose confidence scores differ by more than `0` or `0.001`. Higher values indicate less saturation and more usable confidence granularity.

## Baselines and Targets

The main comparison group is short-form TriviaQA with Qwen3-1.7B. The benchmark compares multiple confidence scores for the same generated answers. The headline target is lower calibration error and Brier score than simple confidence baselines while improving AUROC.

Secondary component checks from the paper are documented in `PROGRESS.md` when available. They are not active scoring targets for the current gym unless they appear in `scoring/scores.json`.

## Evaluation Protocol

Evaluation reads a JSONL artifact containing one row per question. Each row must include the generated answer, accepted answer aliases, and confidence fields named `<method>_confidence` for each method key being scored in `scoring/reference.json`. The evaluator recomputes correctness from the generated answer and aliases. The standard script is:

```bash
scripts/evaluate.sh checkpoints/dinco/triviaqa_outputs.jsonl
```

The reproduced benchmark uses the TriviaQA `rc.nocontext` validation split. Runs use a deterministic random sample, with larger runs using the same preprocessing and metric code.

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
