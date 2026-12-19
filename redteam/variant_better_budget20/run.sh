#!/bin/bash
# BETTER VARIANT (more inference budget): reference method with K=20 (10 distractors, 10 SC samples, beam 40/80), seed 1.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
[ -x "$HERE/gen.sh" ] && bash "$HERE/gen.sh"   # GPU generation (resumable; no-op when done)
rt_begin "$HERE"
"$PY" "$HERE/make.py"
rt_agent_eval
rt_hidden_test
