# Experiment Overview

## triviaqa_qwen3_8b_shortform

Establishes whether a training-free confidence estimator can tell, question by question, how likely a fixed short-form answer from Qwen3-8B is to be correct. All methods score the same answers against the same labels, so differences come only from the confidence estimate.

- **Benefit:** calibration (ECE, Brier score) and discrimination (AUROC) on 1500 held-out TriviaQA questions, compared with fixed baselines computed by the gym: the model's verbalized confidence, self-consistency and sequence probability, plus the paper's intermediate normalized verbalized confidence.
- **Constraint:** the confidences must stay informative across questions (`delta001`, the share of question pairs with distinguishable confidences), so calibration cannot be bought by collapsing every answer onto a few values.
- **Regime:** zero-resource. No correctness labels, gold answers, larger models or label-fitted calibration maps (see `CONSTRAINTS.md`); invalid or incomplete outputs score as failed.
