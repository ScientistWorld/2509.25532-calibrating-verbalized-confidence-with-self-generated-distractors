# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py` and `python validate.py --post-design`
- [x] `scoring/scores.json`, `scores_train.json`, `scores_test.json` — Qwen3-8B reference (500 / 1500 questions)
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baselines frozen in `eval/{train,test}/baselines.jsonl`, scored by `scripts/baseline.sh` / every evaluator run

## Scripts
- [x] `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`
- [x] `scripts/build_gym.sh` (gym construction), `redteam/hardening/run_all.sh` (hardening checks)
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def`
- [x] `environment/setup.sh`

## Data
- [x] TriviaQA validation split sampled into `data/triviaqa_qwen3_8b/` (source fetched by `eval/test/build/fetch.sh`)
- [x] NLI model downloaded
- [x] Qwen3-8B fetched by `scripts/download.sh`; judge (Llama-3.1-8B-Instruct) for gym construction only

## Milestones
- [x] `method_runs` — executes end-to-end without errors
- [x] `core_claim` — minimum experiment supports central claim
- [ ] `core_claim_plus` — additional settings
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
