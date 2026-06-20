# Evaluation

## Metrics

The primary metrics are expected calibration error, Brier score, and AUROC.

Expected calibration error uses 10 equal-width confidence bins on `[0, 1]`. For each bin, it measures the absolute gap between mean confidence and empirical accuracy, weighted by the number of examples in the bin. Lower is better.

Brier score is the mean squared error between confidence and the binary correctness label. Lower is better.

AUROC measures whether confidence ranks correct answers above incorrect answers. Higher is better.

The evaluator also reports a saturation diagnostic: the absolute difference between the fraction of examples with confidence at least `0.9` and the accuracy of those examples. Lower is better. This is included to expose pathological overconfident behavior.

## Baselines and Targets

The main comparison group is short-form TriviaQA with Qwen3-1.7B. The paper reports raw verbalized confidence, self-consistency, normalized verbalized confidence, and the combined confidence score. The headline target is lower calibration error and Brier score than raw verbalized confidence while improving AUROC.

The second comparison group is an ablation of the semantic weighting used while estimating confidence from alternative answers. This checks that the confidence improvement depends on semantic filtering rather than only on adding more generated alternatives.

## Evaluation Protocol

Evaluation reads a JSONL artifact containing one row per question. Each row must include the generated answer, a binary correctness label, and one or more confidence fields. The standard script is:

```bash
scripts/evaluate.sh checkpoints/dinco/triviaqa_outputs.jsonl
```

The reproduced benchmark uses the TriviaQA `rc.nocontext` validation split. For the first submitted job, the run script evaluates a fixed prefix of the validation split to keep the smoke test within budget; larger runs use the same preprocessing and metric code.
