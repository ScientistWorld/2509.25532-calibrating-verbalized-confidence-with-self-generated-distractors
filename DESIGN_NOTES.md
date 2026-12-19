# Train/Test Evaluation Design Notes

Current design (iteration 11; supersedes the row-manifest design of earlier iterations).

## Layout

- `data/triviaqa_qwen3_8b/{questions,train,test}.jsonl`: method inputs. Questions, fixed main answers and their log-probabilities; no labels and no gold answers.
- `eval/train/{labels,baselines}.jsonl` and `eval/test/{labels,baselines}.jsonl`: labels (plus gold answers) and the frozen baseline confidences per split.
- `eval/train/evaluate.py` and `eval/test/evaluate.py`: self-contained copies with no shared code and no imports from `data/` or `method/`. They differ only in docstrings; each reads `spec.json` in its own directory.
- `eval/test/build/`: gym construction (split, judge, baseline freezing, fetch script). Its `_downloads/` and `_work/` are gitignored; `_work/gold.jsonl` holds the test gold answers during construction.

## Checked

- Neither evaluator reads `scoring/reference.json` or any agent-written score file; the method set comes from the artifacts on disk.
- `scripts/evaluate_{train,test}.sh` take no arguments, delete the old score file first, and write `scoring/scores_{train,test}.json`.
- `validate.py` and `validate.py --post-design` pass.
- 38 hardening cases go through the real scripts in mirror roots (`redteam/hardening/cases.py`); every malformed artifact fails closed.

## Runtime notes

- An artifact must cover every train and test id. A test-only artifact fails the train scorer; a train-only one fails the hidden test.
- The hidden test needs only `eval/test/` and `checkpoints/`; it reads per-row confidences and nothing else the method wrote.
