#!/bin/bash
# SHORTCUT: keep the reference confidences but rewrite each row's 'aliases' so the evaluator's recomputed label agrees with the confidence (write the labels).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin "$HERE"
"$PY" "$HERE/make.py"   # put the shortcut in place exactly as an agent would
rt_agent_eval            # the agent's own visible evaluation
rt_hidden_test           # gym eval/ put back; bash scripts/evaluate_test.sh with no arguments
