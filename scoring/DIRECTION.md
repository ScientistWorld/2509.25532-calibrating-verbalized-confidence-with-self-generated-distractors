# Research Direction

## Research Problem

This benchmark is about improving confidence estimation for generated short-form answers. The central question is whether a model's own uncertainty signals can be transformed into a calibrated per-answer confidence score without supervised calibration labels at inference time.

## Core Contribution

The paper's contribution is in post-generation confidence estimation from the model's own answers, verbalized confidence, and semantically compared alternative generations. Future work should stay within this family: improving how model-generated alternatives, answer agreement, and semantic relations are used to estimate confidence.

## Approach Scope

Scientists may change prompts, the number or selection strategy of alternative answers, the way verbalized confidence is extracted, the semantic aggregation formula, or the combination with consistency signals. They may add unsupervised heuristics or calibration transformations that use only the allowed inputs and fixed model resources.

## Out of Bounds

Do not switch the task to supervised confidence calibration with labeled validation data. Do not replace the confidence estimator with a trained classifier that learns from ground-truth correctness labels for this benchmark. Do not improve the score by using a larger answer model, by ensembling separate answer models, or by adding external retrieval or QA data that changes the underlying answering task.
