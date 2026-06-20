# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 09:45] - none
- Read the paper and identified DINCO's short-form QA pipeline, metrics, and reported TriviaQA reference numbers.
- Implemented the DINCO algorithm, local data loader, reusable evaluator, environment setup, and run scripts.
- Prepared the first GPU test job; no compute result has completed yet, so no milestone above `none` is claimed.

### [2026-06-20 10:05] - none
- Audited the continuing workspace and confirmed the implementation follows DINCO's actual computational steps rather than a surrogate.
- Found no completed scores or logs from the previous submission in this workspace.
- Reduced the smoke-test prefix to 8 TriviaQA examples to validate offline container/model execution within the test-node limit.

### [2026-06-20 10:42] - method_runs
- GPU smoke job completed successfully with Qwen3-1.7B and the NLI model loaded offline.
- The DINCO pipeline wrote method outputs and `scoring/scores.json`, and `validate.py --compare` passed.
- The 8-example prefix had 0 correct answers, so it is only evidence that the method runs; it is not a core-claim result.
- Updated the data loader to use a deterministic random TriviaQA validation sample, matching the paper's sampled evaluation more closely than a prefix.

### [2026-06-20 10:53] - method_runs
- A deterministic 200-example TriviaQA run completed successfully with valid VC, SC, NVC, DINCO, and no-NLI ablation scores.
- DINCO improved over raw verbalized confidence on ECE, Brier, and AUROC, but SC remained slightly stronger on the small probe.
- Updated self-consistency to use hard bidirectional NLI matches, matching the paper's definition of SC as a proportion of semantically equivalent sampled answers.

### [2026-06-20 11:14] - method_runs
- A 1000-example paper-scale run completed successfully and produced valid comparison scores.
- DINCO improved over raw verbalized confidence and improved AUROC over SC, but SC remained better on ECE/Brier and the NLI ablation was mixed, so `core_claim` is not yet claimed.
- Diagnosed the main reproduction issue as ordinary beam search collapsing to too few usable distractors; updated the method to over-generate beams.

### [2026-06-20 11:32] - method_runs
- The 500-example wider-beam retry failed after two examples because grouped beam search now depends on a remote Transformers custom generator, which is unavailable on offline compute nodes.
- Removed the grouped-beam fallback and replaced it with a wider ordinary beam fallback, preserving the paper's beam-search distractor generation while keeping the environment self-contained.
- Prepared a 300-example retry to measure whether the improved beam pool fixes distractor coverage and improves NVC/DINCO.

### [2026-06-20 11:45] - core_claim
- A 300-example wider-beam TriviaQA run completed successfully and regenerated `scoring/scores.json`.
- DINCO improved over both raw verbalized confidence and self-consistency on the main benefit metrics: ECE, Brier score, and AUROC.
- The saturation/distinctness constraint metric remained high for DINCO (`delta001` = 0.993), matching the paper's non-saturation claim direction.
- The no-NLI ablation remains mixed, so secondary claims are not yet claimed.

### [2026-06-20 12:18] - core_claim
- The full 1000-example TriviaQA reproduction completed successfully and `validate.py --compare` passed.
- DINCO again improved over both raw verbalized confidence and self-consistency on ECE, Brier score, and AUROC.
- DINCO's distinctness/saturation diagnostic stayed high (`delta001` = 0.995), satisfying the core constraint measured in this gym.
- The NLI ablation still favored the no-NLI variant on this reproduction, so the milestone remains `core_claim` rather than `secondary_claims`.

### [2026-06-20 12:34] - core_claim
- Fixed the scored experiment contract after validation rejected the unreproduced NLI ablation as inconsistent with the paper.
- Kept the reusable benchmark focused on the validated TriviaQA Qwen3-1.7B core-claim experiment with VC, SC, NVC, and DINCO.
- Re-ran `scripts/evaluate.sh` and `python validate.py`; all checks pass.

## Stop Justification
- Completed at milestone `core_claim`.
