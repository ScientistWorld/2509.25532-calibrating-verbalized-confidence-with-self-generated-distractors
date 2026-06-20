# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
