# Research Direction

## Research Problem

Turn an LLM's own uncertainty signals into a calibrated per-answer probability of correctness, without labels: for a fixed short-form answer, estimate how likely it is to be right, so that confidence p means "right about p of the time" and right answers rank above wrong ones.

## Core Contribution of the Paper

Post-generation, training-free confidence estimation from the answering model itself: what it says when asked to validate answers, what it generates when asked the question again, and how these relate semantically. Scientists should work within this family.

## Approach Scope

In scope:
- prompts and extraction of the model's stated confidence;
- how alternative answers are generated, selected, filtered and compared;
- how semantic relations (entailment, contradiction, duplication) are used;
- how generation-side signals (sampling consistency, beam scores, token likelihoods) and validation-side signals are combined;
- how a fixed generation budget is allocated.

Ideas may be heuristic, but every constant must come from the method's design, not from fitting to correctness labels.

## Out of Bounds

- Supervised or post-hoc calibration: Platt/temperature/isotonic/histogram maps, or scaling/power constants tuned to labels, and classifiers trained on correctness.
- Changing the answers, using a larger or different LLM, external retrieval or QA data, or gold answers.
- Gaming the artifact: the test recomputes every metric from per-row confidences, and an invalid artifact scores as failed.
