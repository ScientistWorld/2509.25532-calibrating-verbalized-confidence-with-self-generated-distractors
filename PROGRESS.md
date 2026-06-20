# Progress

## What Works

- Read the DINCO paper and extracted the short-form QA method, metrics, and reported TriviaQA reference numbers.
- Implemented the paper's DINCO computation for short-form QA in `method/dinco_shortform.py`: main answer generation, verbalized P(True), beam distractors, NLI-based duplicate/contradiction weighting, normalized verbalized confidence, self-consistency, and final DINCO averaging.
- Implemented method-independent data loading and correctness checks in `data/triviaqa.py`.
- Implemented reusable evaluation in `eval/` and shell entry points in `scripts/`.
- Downloaded the TriviaQA validation parquet and the NLI model locally; Qwen3-1.7B is available through the local downloads path.
- A GPU smoke job completed end-to-end on 8 TriviaQA examples, proving that the method, evaluator, offline model loading, and container environment run successfully.

## Results

The 8-example smoke run produced real scores, but all generated main answers were marked incorrect. This establishes `method_runs` only; AUC was undefined and the result cannot support `core_claim`.

Paper reference targets currently recorded:

- TriviaQA Qwen3-1.7B: VC, SC, NVC, and DINCO ECE/Brier/AUROC from Table 1.
- Saturation distinctness diagnostic `delta0`/`delta001` for VC, SC, and DINCO from Table 4.
- NLI ablation ECE/Brier/AUROC from Table 5.

## Remaining

- Run the GPU smoke job and inspect `scoring/scores.json`.
- Run the deterministic random 200-example TriviaQA job and inspect whether DINCO improves calibration over raw verbalized confidence and the no-NLI ablation.
- If the randomized run is still poor, diagnose answer formatting, P(True) extraction, NLI label mapping, and correctness matching before claiming `core_claim`.

## Issues

- The compute nodes have no internet, so all HuggingFace model loading is forced through local paths and offline environment variables.
- The first job uses Qwen3-1.7B to fit the budget. This is one of the paper's evaluated models, but the NLI ablation reference table was reported for Qwen3-8B.
- Continuing-agent audit on 2026-06-20 found no completed `scoring/scores.json` or job logs in the workspace, so the next step is another smoke submission.
- The 8-example prefix was not representative enough for a calibration benchmark because it produced no positive labels. The loader now supports deterministic random sampling from the validation split.

## Deviations from Paper

- **Scale:** The paper evaluates 1000 sampled TriviaQA examples. The next submitted job uses a smaller deterministic random sample while preserving the paper's generation, confidence, distractor, NLI-weighting, and evaluation procedure. Larger runs can raise the limit with `DINCO_LIMIT`.
- **Correctness judge:** The paper uses an LLM judge for correctness in some QA settings. This gym uses TriviaQA answer aliases with normalized exact/substring matching so `eval/` remains self-contained, reusable, and independent of `method/`. This changes the evaluator, not the DINCO algorithm.
- **Reference alignment:** The core reproduction uses the paper's Qwen3-1.7B open-model setting. The NLI ablation reference values in Table 5 are for Qwen3-8B, so the ablation is treated as a component-direction check rather than an exact numeric target for the first 1.7B run.
