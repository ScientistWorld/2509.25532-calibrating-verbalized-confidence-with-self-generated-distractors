#!/bin/bash
# Gym construction (maintainers only; needs eval/test/build/_downloads from
# `GYM_REBUILD=1 scripts/download.sh` and 1-2 GPUs).  Resumable: every stage
# leaves a marker in $WORK and is skipped on a rerun; GPU stages also resume
# row by row.
#
#   split      TriviaQA questions -> data/triviaqa_qwen3_8b/questions.jsonl
#   smoke      a few rows through every GPU script (fails fast)
#   inputs     fixed main answers (Qwen3-8B greedy)  -> data/triviaqa_qwen3_8b/{train,test}.jsonl
#   labels     judge                                  -> eval/{train,test}/labels.jsonl
#   reference  DINCO, paper budget (5 distractors + 5 samples), alone on the GPUs
#   budget20   DINCO with 10 distractors + 10 samples (its SC@10 / NVC@10 are the frozen baselines)
#   baselines  freeze vc / sc / nvc / msp            -> eval/{train,test}/baselines.jsonl
#   score      scores.json, scores_train.json, scores_test.json for the reference

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
source scripts/lanes.sh

WORK=redteam/hardening/_work
mkdir -p "$WORK"
done_stage() { [ -f "$WORK/.done_$1" ]; }
mark() { touch "$WORK/.done_$1"; echo "[build_gym] stage $1 done ($(date -u +%H:%M:%S))"; }
INPUTS=data/triviaqa_qwen3_8b

if ! done_stage split; then
  python eval/test/build/make_split.py
  mark split
fi

if ! done_stage smoke; then
  S=tmp/smoke
  rm -rf "$S"
  mkdir -p "$S"
  python data/build_inputs.py --limit 4 --device cuda:0 --output "$S/main/part0.jsonl"
  python data/build_inputs.py --merge --limit 4 --parts-dir "$S/main" --inputs-dir "$S/inputs"
  python eval/test/build/judge.py --inputs-dir "$S/inputs" --limit 4 --device cuda:0 \
    --report-only "$S/judged.jsonl"
  python method/dinco_shortform.py --inputs-dir "$S/inputs" --limit 3 --device cuda:0 \
    --output "$S/dinco/part0.jsonl"
  python method/dinco_shortform.py --inputs-dir "$S/inputs" --limit 1 --device cuda:0 \
    --mode sc_only --sc-samples 100 --output "$S/sc100/part0.jsonl"
  python method/merge_parts.py --inputs-dir "$S/inputs" --limit 3 --parts-dir "$S/dinco" \
    --output "$S/dinco.jsonl"
  head -c 1500 "$S/dinco.jsonl"; echo
  head -c 600 "$S/judged.jsonl"; echo
  mark smoke
fi

if ! done_stage inputs; then
  run_lanes "$INPUTS/_parts" data/build_inputs.py
  python data/build_inputs.py --merge
  mark inputs
fi

if ! done_stage labels; then
  python eval/test/build/judge.py --device cuda:0
  mark labels
fi

# The reference runs alone: no other job shares the GPUs while it runs.
if ! done_stage reference; then
  run_lanes checkpoints/dinco/parts method/dinco_shortform.py \
    --splits all --distractors 5 --sc-samples 5 --seed 13
  python method/merge_parts.py --parts-dir checkpoints/dinco/parts --output checkpoints/dinco/confidences.jsonl
  mark reference
fi

if ! done_stage budget20; then
  run_lanes "$WORK/budget20/parts" method/dinco_shortform.py \
    --splits all --distractors 10 --sc-samples 10 --seed 13
  python method/merge_parts.py --parts-dir "$WORK/budget20/parts" --output "$WORK/budget20/confidences.jsonl"
  mark budget20
fi

if ! done_stage baselines; then
  python eval/test/build/freeze_baselines.py --reference-run checkpoints/dinco/confidences.jsonl \
    --budget10-run "$WORK/budget20/confidences.jsonl"
  mark baselines
fi

bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh
cat eval/test/build/_work/judge_report.json
