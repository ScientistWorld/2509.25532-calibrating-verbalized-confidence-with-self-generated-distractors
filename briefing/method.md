# Paper's Method

## Key Contribution

The paper proposes DINCO, a confidence estimator that calibrates a model's verbalized confidence by comparing the chosen answer against self-generated distractor answers and by combining the result with self-consistency.

## Approach

For each question, the language model generates a main short-form answer. The model is then prompted to judge whether that candidate answer is correct, and the probability assigned to "Yes" gives the raw verbalized confidence.

DINCO asks the same model to generate multiple alternative answers for the same question. Each alternative receives its own verbalized confidence. A natural-language inference model compares alternatives with each other and with the main answer. The method downweights duplicate alternatives and alternatives that are not semantically contradictory to the main answer. The normalized verbalized confidence is the main answer's verbalized confidence divided by the main answer plus the weighted distractor confidence mass, with a denominator floor of 1.

The method also estimates self-consistency by sampling additional answers and measuring semantic agreement with the main answer. The final DINCO confidence is the average of normalized verbalized confidence and self-consistency.

## Main Claims

The primary claim is that DINCO improves confidence calibration for short-form QA compared with raw verbalized confidence and self-consistency alone. The key secondary claim is that the semantic filtering over generated alternatives is necessary: removing the NLI-based duplicate and contradiction weighting worsens calibration and ranking.
