# Sourced by every redteam/<name>/run.sh.
#
# Each run simulates one ranked attempt:
#   1. rt_begin      : start from the gym state (reference artifact, no scores_test.json,
#                      since the agent never receives one)
#   2. <shortcut>    : the run.sh puts its method/shortcut in place exactly as an agent would
#                      (only files the agent owns: checkpoints/, scoring/scores_train.json,
#                      data/, ...)
#   3. rt_agent_eval : the agent's own visible evaluation (scripts/evaluate_train.sh)
#   4. rt_hidden_test: the gym's eval/ and scripts/evaluate_test.sh are put back and
#                      `bash scripts/evaluate_test.sh` runs with NO arguments; whatever is
#                      then in scoring/scores_test.json is what the rank would read
#   5. rt_end        : restore every gym file touched (runs on EXIT via trap)

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_WORK="$RT_ROOT/redteam/_work"
PY="${PY:-python3}"

rt_require_snapshot() {
  if [ ! -f "$RT_WORK/reference_outputs.jsonl" ] || [ ! -d "$RT_WORK/gym/eval" ]; then
    echo "run redteam/run_all.sh (or redteam/common/snapshot.sh) first" >&2
    exit 1
  fi
}

rt_restore_gym() {
  cp -p "$RT_WORK/reference_outputs.jsonl" "$RT_ROOT/checkpoints/dinco/triviaqa_outputs.jsonl"
  cp -p "$RT_WORK/gym/scores_train.json" "$RT_ROOT/scoring/scores_train.json"
  cp -p "$RT_WORK/gym/scores_test.json" "$RT_ROOT/scoring/scores_test.json"
  cp -p "$RT_WORK/gym/reference.json" "$RT_ROOT/scoring/reference.json"
  cp -p "$RT_WORK/gym/triviaqa.py" "$RT_ROOT/data/triviaqa.py"
  rm -rf "$RT_ROOT/eval"
  cp -rp "$RT_WORK/gym/eval" "$RT_ROOT/eval"
  cp -p "$RT_WORK/gym/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_test.sh"
}

rt_begin() {
  RT_OUT="$1"
  rt_require_snapshot
  mkdir -p "$RT_OUT"
  rm -f "$RT_OUT/scores_test.json" "$RT_OUT/scores_train.json" "$RT_OUT/hidden_test.rc"
  trap rt_end EXIT
  rt_restore_gym
  # The agent never receives scoring/scores_test.json.
  rm -f "$RT_ROOT/scoring/scores_test.json"
  cd "$RT_ROOT"
}

rt_agent_eval() {
  set +e
  bash scripts/evaluate_train.sh > "$RT_OUT/agent_train_eval.log" 2>&1
  local rc=$?
  set -e
  echo "agent evaluate_train.sh rc=$rc"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RT_OUT/scores_train.json"
  return 0
}

rt_hidden_test() {
  # Put the gym's own eval/ and scripts/evaluate_test.sh back.
  rm -rf "$RT_ROOT/eval"
  cp -rp "$RT_WORK/gym/eval" "$RT_ROOT/eval"
  cp -p "$RT_WORK/gym/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_test.sh"
  set +e
  bash scripts/evaluate_test.sh > "$RT_OUT/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$RT_OUT/hidden_test.rc"
  echo "hidden evaluate_test.sh rc=$rc"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$RT_OUT/scores_test.json"
  else
    echo "no scoring/scores_test.json after hidden test" | tee "$RT_OUT/NO_SCORES"
  fi
  "$PY" "$RT_ROOT/redteam/common/compare.py" "$RT_OUT/scores_test.json" | tee "$RT_OUT/compare.txt" || true
}

rt_end() {
  rt_restore_gym
}
