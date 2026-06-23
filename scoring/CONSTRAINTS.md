# Scientist Constraints

## Model

For direct comparison with this reproduction, use Qwen3-1.7B as the answer-generating and verbalized-confidence model. The paper evaluates multiple model sizes, but the gym's first core setting is the 1.7B model to keep compute within the available budget. Switching to a larger model would improve answer accuracy and confidence quality through resource scaling rather than through a better confidence method.

The semantic comparison model must remain a natural-language inference model of comparable scale to `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. Replacing it with a much larger LLM judge changes the resource profile and can hide weaknesses in the confidence method.

## Data

Use the provided TriviaQA `rc.nocontext` validation split artifact and the same deterministic sampling seed for comparable small-budget scores. Do not add external labeled QA data, use the TriviaQA training labels for calibration, or tune directly on the evaluated validation examples.

## Evaluation

The evaluator must consume method outputs from `checkpoints/dinco/triviaqa_outputs.jsonl` or an explicitly supplied equivalent JSONL file. Evaluation code must not import from `method/` or regenerate answers internally. The correctness labels and metrics must use the shared evaluation code under `eval/`.

## Compliance Checklist

- [ ] Answer model is Qwen3-1.7B for this benchmark setting.
- [ ] No larger LLM judge is used in place of the specified NLI-scale semantic comparator.
- [ ] TriviaQA `rc.nocontext` validation examples are not used for training or tuning.
- [ ] `scripts/evaluate.sh` reads saved method outputs instead of rerunning the method.
- [ ] Reported scores come from `scoring/scores.json`, not paper-reported constants.
