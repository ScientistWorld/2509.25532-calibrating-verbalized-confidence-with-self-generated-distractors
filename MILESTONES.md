# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 00:00] - core_claim
- Audited the existing DINCO implementation and verified it implements the paper's computational steps for short-form QA: beam distractor generation, independent verbalized P(True), NLI uniqueness/contradiction weighting, self-consistency, and the final combined score.
- Verified `scripts/evaluate.sh` is method-independent and reproduces `scoring/scores.json` from the saved 1000-example artifact.
- Confirmed the 1000-example TriviaQA run supports the core claim: DINCO improves over raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC.

## Stop Justification
- Completed at milestone `core_claim`. The secondary NLI ablation remains unreproduced and is documented in `PROGRESS.md`.
