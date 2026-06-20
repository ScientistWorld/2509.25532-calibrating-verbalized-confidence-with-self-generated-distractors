# Progress

## What Works

- Read the DINCO paper and extracted the short-form QA method, metrics, and reported TriviaQA reference numbers.
- Implemented the paper's DINCO computation for short-form QA in `method/dinco_shortform.py`: main answer generation, verbalized P(True), beam distractors, NLI-based duplicate/contradiction weighting, normalized verbalized confidence, self-consistency, and final DINCO averaging.
- Implemented method-independent data loading and correctness checks in `data/triviaqa.py`.
- Implemented reusable evaluation in `eval/` and shell entry points in `scripts/`.
- Downloaded the TriviaQA validation parquet and the NLI model locally; Qwen3-1.7B is available through the local downloads path.

## Results

No reproduced scores are available yet. The workspace is prepared for the first GPU test job, which will run DINCO on a fixed prefix of TriviaQA and write `scoring/scores.json`.

Paper reference targets currently recorded:

- TriviaQA Qwen3-1.7B: VC, SC, NVC, and DINCO ECE/Brier/AUROC from Table 1.
- Saturation distinctness diagnostic `delta0`/`delta001` for VC, SC, and DINCO from Table 4.
- NLI ablation ECE/Brier/AUROC from Table 5.

## Remaining

- Run the GPU smoke job and inspect `scoring/scores.json`.
- If the method runs but scores are poor, diagnose answer formatting, P(True) extraction, NLI label mapping, and correctness matching before claiming `core_claim`.
- Expand from the smoke prefix to a larger TriviaQA subset if the first job succeeds within budget.

## Issues

- The compute nodes have no internet, so all HuggingFace model loading is forced through local paths and offline environment variables.
- The first job uses Qwen3-1.7B to fit the budget. This is one of the paper's evaluated models, but the NLI ablation reference table was reported for Qwen3-8B.
- Continuing-agent audit on 2026-06-20 found no completed `scoring/scores.json` or job logs in the workspace, so the next step is another smoke submission.

## Deviations from Paper

- **Scale:** The paper evaluates 1000 TriviaQA examples. The first submitted job uses a smaller fixed prefix as a smoke test while preserving the paper's generation, confidence, distractor, NLI-weighting, and evaluation procedure. Larger runs can raise the limit with `DINCO_LIMIT`.
- **Correctness judge:** The paper uses an LLM judge for correctness in some QA settings. This gym uses TriviaQA answer aliases with normalized exact/substring matching so `eval/` remains self-contained, reusable, and independent of `method/`. This changes the evaluator, not the DINCO algorithm.
- **Reference alignment:** The core reproduction uses the paper's Qwen3-1.7B open-model setting. The NLI ablation reference values in Table 5 are for Qwen3-8B, so the ablation is treated as a component-direction check rather than an exact numeric target for the first 1.7B run.
