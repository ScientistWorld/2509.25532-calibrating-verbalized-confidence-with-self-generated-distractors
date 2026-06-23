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
