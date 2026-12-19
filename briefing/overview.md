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
