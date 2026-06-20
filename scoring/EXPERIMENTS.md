# Experiment Overview

## triviaqa_qwen3_1_7b_shortform

This experiment tests the paper's central confidence-estimation claim on short-form open-domain QA. It compares several confidence scores for the same generated answers and checks whether the final score is better calibrated and better ranked than simpler alternatives.

## triviaqa_qwen3_1_7b_nli_ablation

This experiment tests whether semantic filtering of alternative answers matters. It compares the reproduced confidence scores with and without the semantic weighting condition to check whether the added semantic comparison contributes to calibration rather than merely adding more generated text.
