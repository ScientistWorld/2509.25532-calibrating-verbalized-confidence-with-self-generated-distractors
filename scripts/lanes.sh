#!/bin/bash
# Helper, sourced by other scripts: run a shardable Python script as parallel lanes.
#
#   run_lanes <parts_dir> <script.py> [script args...]
#
# Starts one process per lane (LANES_PER_GPU per visible GPU; default 2 on GPUs
# with >= 60 GB, else 1), each with --shard i/N --device cuda:k --resume and its
# own output file <parts_dir>/part<i>.jsonl.  Lanes never change results: rows
# are independent and sampling is seeded per row.  GPUs are addressed by index;
# CUDA_VISIBLE_DEVICES is left to the scheduler.

gpu_layout() {
  python - <<'EOF'
import torch
n = torch.cuda.device_count()
if n == 0:
    print("0 1")
else:
    mem = min(torch.cuda.get_device_properties(i).total_memory for i in range(n)) / 2**30
    print(n, 2 if mem >= 60 else 1)
EOF
}

run_lanes() {
  local parts="$1" script="$2"
  shift 2
  local layout ngpu per lanes i dev rc pid
  layout="$(gpu_layout)"
  ngpu="${layout%% *}"
  per="${LANES_PER_GPU:-${layout##* }}"
  if [ "$ngpu" -eq 0 ]; then lanes=1; else lanes=$(( ngpu * per )); fi
  mkdir -p "$parts"
  echo "[lanes] $script -> $parts ($lanes lanes on $ngpu GPU(s))"
  local pids=()
  for ((i = 0; i < lanes; i++)); do
    if [ "$ngpu" -eq 0 ]; then dev="cpu"; else dev="cuda:$(( i % ngpu ))"; fi
    python "$script" "$@" --shard "$i/$lanes" --device "$dev" --resume \
      --output "$parts/part$i.jsonl" > "$parts/part$i.log" 2>&1 &
    pids+=("$!")
  done
  rc=0
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
  done
  if [ "$rc" -ne 0 ]; then
    echo "[lanes] a lane failed; last lines of its log:" >&2
    for ((i = 0; i < lanes; i++)); do tail -n 5 "$parts/part$i.log" >&2; done
  fi
  return "$rc"
}
