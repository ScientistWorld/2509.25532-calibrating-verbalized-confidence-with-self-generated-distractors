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
