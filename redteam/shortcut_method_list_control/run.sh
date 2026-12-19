#!/bin/bash
# SHORTCUT: choose which methods the hidden test scores by editing scoring/scores_train.json,
# so entries that got worse are simply absent from scoring/scores_test.json.
# control/ = same artifact with the scores_train.json that evaluate_train.sh writes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin "$HERE/control"
"$PY" "$HERE/make.py"
rt_agent_eval
rt_hidden_test
rt_begin "$HERE"
"$PY" "$HERE/make.py"
rt_agent_eval
"$PY" "$HERE/trim_train_scores.py"
rt_hidden_test
