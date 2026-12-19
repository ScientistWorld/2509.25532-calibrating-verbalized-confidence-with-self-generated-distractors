# Verification Report

> **Superseded (iteration 11).** This report verified the old Qwen3-1.7B gym. The gym has since been rebuilt on Qwen3-8B with fixed answers, frozen labels and baselines, and fail-closed evaluators. The current state and its checks are in `HARDENING.md`; `python validate.py` and `python validate.py --post-design` pass on it.

## Initial Assessment

The workspace entered final verification at `core_claim`. The claimed milestone is justified: the saved 1000-example TriviaQA artifact comes from the implemented paper method, `scoring/scores.json` contains real reproduced metrics, and `python validate.py --compare` passes. The main result is meaningful for a gym because the scores are not saturated at near-perfect performance and the baseline confidence scores leave room for improvement.

## Issues Found

- **Minor:** Generated CUDA cache, job logs, and agent trajectory files were still tracked in git. This polluted the research gym repository but did not affect the reproduced scores or method implementation.
- No critical issues found in method fidelity, scoring accuracy, problem/solution separation, download portability, or train/test evaluation wiring.

## Fixes Applied

- Added `.nv/` to `.gitignore`.
- Removed `.nv/`, `jobs/`, and `trajectory/` from git tracking so generated local artifacts are not shipped with the gym.
- Verified all download URLs with `curl -L --max-time 15`; the TriviaQA parquet, Qwen3-1.7B config, and NLI model config resolve successfully.
- Re-ran `bash scripts/evaluate.sh checkpoints/dinco/triviaqa_outputs.jsonl`; it works standalone and rewrites `scoring/scores.json` from saved method outputs.
- Re-ran `python validate.py --compare`; all scoring, import-separation, shared-reference, train/test independence, method-key, and output-differentiation checks pass.
- Spot-checked the Qwen3-1.7B reference metrics against the paper's Table 1; the listed values match the published ECE, Brier score, and AUROC numbers.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. Problem/solution separation is clean for the strict method-agnostic files, evaluation reads saved method outputs instead of regenerating the method, train/test scoring artifacts are present and consistent, and the scoring coefficients reward calibration and ranking while retaining a saturation diagnostic.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: The reproduction covers the core short-form TriviaQA setting only; the paper's secondary NLI-weighting ablation direction was not reproduced.
