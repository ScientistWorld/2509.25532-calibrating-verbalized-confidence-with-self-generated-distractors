# Evaluation Targets

## Primary: triviaqa_qwen3_1_7b_shortform

Tests whether a confidence estimator can improve per-answer calibration for short-form open-domain QA while preserving ranking of correct answers above incorrect answers.

- **Primary metric**: `ece` (lower is better)
- **Additional benefit metrics**: `brier` (lower is better), `auc` (higher is better)
- **Constraint metric**: `delta001` (higher is better), included to penalize overconfident saturation by rewarding distinct confidence values across examples
- **How to run**: `scripts/method.sh` writes `checkpoints/dinco/triviaqa_outputs.jsonl`; `scripts/evaluate.sh` computes metrics and writes `scoring/scores.json`.
