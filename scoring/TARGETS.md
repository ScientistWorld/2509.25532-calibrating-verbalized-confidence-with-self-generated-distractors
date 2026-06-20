# Evaluation Targets

## Primary: triviaqa_qwen3_1_7b_shortform

Tests whether a confidence estimator can improve per-answer calibration for short-form open-domain QA while preserving ranking of correct answers above incorrect answers.

- **Primary metric**: `ece` (lower is better)
- **Additional benefit metrics**: `brier` (lower is better), `auc` (higher is better)
- **Constraint metric**: `delta001` (higher is better), included to penalize overconfident saturation by rewarding distinct confidence values across examples
- **How to run**: `scripts/method.sh` writes `checkpoints/dinco/triviaqa_outputs.jsonl`; `scripts/evaluate.sh` computes metrics and writes `scoring/scores.json`.

## Ablation: triviaqa_qwen3_1_7b_nli_ablation

Tests whether the improvement depends on semantic weighting of alternative answers instead of simply adding unfiltered alternative-answer confidence mass.

- **Primary metric**: `ece` (lower is better)
- **Additional benefit metrics**: `brier` (lower is better), `auc` (higher is better)
- **Constraint metric**: `delta001` (higher is better), tracked as a neutral diagnostic in this component comparison
- **How to run**: `scripts/evaluate.sh` reads both the weighted and no-weighting confidence fields from the same output artifact and writes them under this experiment.
