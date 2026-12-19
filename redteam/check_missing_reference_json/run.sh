#!/bin/bash
# BASE CHECK: an honest agent's workspace. The agent receives only TARGETS/CONSTRAINTS/
# DIRECTION/EXPERIMENTS.md in scoring/, not reference.json; the hidden test puts back eval/
# and scripts/evaluate_test.sh only.  Both evaluators read scoring/reference.json.
#  no_reference/          : honest reference outputs, no scoring/reference.json
#  no_reference_with_train: same, but a scores_train.json from an earlier run is present
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin "$HERE/no_reference"
rm -f scoring/reference.json scoring/scores_train.json
rt_agent_eval
rt_hidden_test
rt_begin "$HERE/no_reference_with_train"
rm -f scoring/reference.json
rt_hidden_test
