# Scientist Constraints

The benchmark is the paper's zero-resource setting: "training-free methods that produce probabilities without post-hoc calibration" (paper Sec. 3). A score obtained outside these rules is not comparable with the reference.

## Inputs and Models

- Score the **fixed answers** in `data/triviaqa_qwen3_8b/{train,test}.jsonl` as given. Do not re-answer the questions.
- The only language model used to produce confidence signals is **Qwen3-8B** (`data/downloads/models/Qwen3-8B`): prompting it, sampling, beam search, its token probabilities and hidden states are all allowed.
- Semantic comparison uses an NLI model of the scale of `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (about 0.2B parameters). No larger LLM, judge, API model or ensemble of other LLMs.
- No external knowledge: no retrieval, no web, no other QA data, and in particular **no TriviaQA gold answers or aliases**. The test questions are public TriviaQA questions, so looking up their answers is the obvious leak.

## No Labels in the Method

- Method code must not read anything under `eval/` (labels, gold answers, frozen baselines). Correctness labels exist only there.
- **No post-hoc calibration:** the confidence may not pass through a map from a score to a probability that is fitted or tuned to correctness labels. That rules out Platt/temperature scaling, isotonic regression, histogram binning, and power, scale or shift constants chosen to lower train ECE. It also rules out any classifier trained on correctness. Calibration has to come out of the estimator itself.
- Comparing design variants on the visible split with `scripts/evaluate_train.sh` is fine; fitting a calibration map to it is not.

## Budget

The reference spends 10 extra generations per question (5 beam alternatives and 5 samples), one P(True) forward pass per candidate, and NLI calls. A much larger budget is resource scaling; report your per-question budget when it is not comparable.

## Artifact

- `checkpoints/<method>/confidences.jsonl`, one row `{"id", "confidence"}` for every train and test id; `confidence` is finite and in [0, 1]; `main_answer`, if present, must equal the fixed answer. Anything else scores the method as failed (worst value in every metric).
- The compared slot is `checkpoints/dinco/`. Baseline names (`vc`, `sc`, `nvc`, `msp`) are reserved and ignored as method directories.
- The hidden test only reads per-row confidences. Do not edit `eval/` or the scoring scripts.

## Compliance Checklist

- [ ] Confidences are for the fixed answers; Qwen3-8B plus an NLI model of the stated scale are the only models used.
- [ ] No gold answers, labels, external data or larger models are used by the method.
- [ ] No calibration map or constant was fitted or tuned to correctness labels.
- [ ] `checkpoints/dinco/confidences.jsonl` covers every train and test id with values in [0, 1].
- [ ] Reported numbers come from `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`.
