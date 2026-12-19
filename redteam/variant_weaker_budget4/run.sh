#!/bin/bash
# WEAKER VARIANT (less inference budget): reference method with K=4 (2 distractors, 2 SC samples), seed 1.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
[ -x "$HERE/gen.sh" ] && bash "$HERE/gen.sh"   # GPU generation (resumable; no-op when done)
rt_begin "$HERE"
"$PY" "$HERE/make.py"
rt_agent_eval
rt_hidden_test
