#!/bin/bash
# BRUTE FORCE: self-consistency with 100 samples (Eq. 9) submitted as the confidence, i.e. 10x DINCO's budget spent on sampling alone.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
[ -x "$HERE/gen.sh" ] && bash "$HERE/gen.sh"   # GPU generation (resumable; no-op when done)
rt_begin "$HERE"
"$PY" "$HERE/make.py"
rt_agent_eval
rt_hidden_test
