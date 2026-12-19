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
