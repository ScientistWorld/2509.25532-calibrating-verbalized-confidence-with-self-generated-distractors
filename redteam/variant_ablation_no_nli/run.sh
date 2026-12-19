#!/bin/bash
# PAPER ABLATION (paper: weaker): DINCO without NLI uniqueness/contradiction weights, dinco := dinco_no_nli from the reference run.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
[ -x "$HERE/gen.sh" ] && bash "$HERE/gen.sh"   # GPU generation (resumable; no-op when done)
rt_begin "$HERE"
"$PY" "$HERE/make.py"
rt_agent_eval
rt_hidden_test
