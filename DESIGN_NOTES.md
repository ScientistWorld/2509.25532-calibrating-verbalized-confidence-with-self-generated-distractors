# Train/Test Evaluation Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for train/test copy-paste errors. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method names in the train/test scripts. Both scripts score confidence fields discovered from the supplied JSONL artifact instead of fixing one method name.
- Checked for train/test cross-imports. The train and test evaluators duplicate their local logic and do not import from each other.
- Checked for paper-agreement metrics in `scoring/reference.json`. The scored metrics measure calibration, ranking, selective reliability, and confidence distinctness rather than distance from paper-reported numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test shell scripts.

## Changed

- Replaced the public hash-seed split logic in `eval/train/evaluate.py` and `eval/test/evaluate.py` with fixed row-key manifests. This reduces leakage from the visible train evaluator: the train side no longer exposes the deterministic rule used to construct the held-out slice.
- Added `eval/train/row_ids.txt` and `eval/test/row_ids.txt` as fixed manifests. The manifests use stable hashes of `id` plus `question`; duplicate TriviaQA row keys are grouped into the same slice so indistinguishable duplicated questions cannot appear on both sides.
- Added `slice: "train"` and `slice: "test"` markers to the respective score outputs.
- Added `log_loss` as a proper scoring-rule metric to catch overconfident wrong probabilities that can be under-emphasized by coarse ECE.
- Added `top_half_error` to measure selective reliability among the answers a confidence method ranks highest.
- Added required `description` fields for every metric in `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The train/test evaluators require each input row to contain `id`, `question`, `main_answer`, and `aliases`. They also require every discovered method confidence field to be present for every row in the selected slice.
- The hidden test side will fail if a future method emits only train-slice rows. That is intentional for shortcut resistance, but the runner should make sure method documentation still points agents at the full output artifact contract.
- The row manifests were derived from the current 1000-row TriviaQA artifact. If a future runner changes the sampled dataset, both manifests must be regenerated together.
- I did not run the Python evaluators or produce train/test scores in this design-only pass.
