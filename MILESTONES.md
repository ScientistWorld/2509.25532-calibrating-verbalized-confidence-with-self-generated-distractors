# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-19 21:40] - core_claim
- Hardening iteration: moved the gym to Qwen3-8B, the paper's primary model, restoring the paper's prompt, judge and Eq. 9 self-consistency.
- Labels and baselines are frozen inside `eval/`. Evaluators fail closed and score every artifact on disk.
- Held-out DINCO: ECE 0.100, Brier 0.153, AUROC 0.874 (paper 0.097 / 0.155 / 0.879). It beats every baseline beyond seed noise, and the NLI ablation now matches the paper.
- `core_claim` stands. The budget-scaling claim (Fig. 8) is not reproduced beyond noise, and the long-form experiments are not part of this gym. See `HARDENING.md`.

### [2026-06-23 04:07] - core_claim
- Final verification kept the milestone at `core_claim`.
- Confirmed method/evaluation separation, standalone scoring, train/test wiring, URL availability, and Table 1 reference values.
- Removed generated CUDA cache, job logs, and trajectory artifacts from git tracking so the repository ships only reusable source, documentation, and scored artifacts.

### [2026-06-23 04:02] - core_claim
- Independent audit confirmed the implementation remains identifiable as the paper's short-form DINCO algorithm: P(True) validation, beam-generated distractors, NLI uniqueness/contradiction weighting, NVC, SC, and the DINCO average are all implemented in `method/dinco_shortform.py`.
- Re-ran `python validate.py --compare`; all scoring, train/test split, and import-separation checks passed.
- No additional job submitted because the current `scripts/run.sh` would only re-score the saved artifact and the workspace is already packaged at `core_claim`.

### [2026-06-23 03:58] - core_claim
- Final verification confirmed the `core_claim` milestone remains justified.
- Removed method-specific wording from strict method-agnostic evaluation documentation.
- Refactored the standalone evaluator to derive scored method keys from `scoring/reference.json`.
- Verified download URLs and reran `python validate.py --compare`; all checks passed.

### [2026-06-23 03:51] - core_claim
- Final audit kept the milestone at `core_claim`.
- Added `log_loss` and `top_half_error` to the standalone evaluator so `scores.json` matches the advertised metric schema.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all checks passed.

### [2026-06-23 03:23] - core_claim
- Continuing-agent audit confirmed the implementation is the paper's DINCO algorithm rather than a surrogate.
- Re-ran lightweight validation and standalone evaluation checks against the saved 1000-example artifact.
- Fixed stale documentation that described deterministic random sampling as prefix evaluation.
- Hardened evaluation so labels are recomputed from `main_answer` and TriviaQA aliases instead of trusting method-supplied correctness.
- Aligned `scripts/method.sh`'s default with the scored 1000-example benchmark size.

### [2026-06-23 03:20] - core_claim
- Verified the saved 1000-example TriviaQA Qwen3-1.7B run in `checkpoints/dinco/triviaqa_outputs.jsonl`.
- `python validate.py --compare` passes with reusable scoring output in `scoring/scores.json`.
- DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC in the reproduced setting, while keeping the saturation diagnostic high.

## Stop Justification
- Completed at milestone `core_claim`.
