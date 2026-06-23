# Reproduction Milestones

**Current: core_claim**

## Progress Log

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
- Further progress would require additional model or dataset settings for `core_claim_plus`; the packaged environment already supports the central paper claim on the main short-form QA setting.
