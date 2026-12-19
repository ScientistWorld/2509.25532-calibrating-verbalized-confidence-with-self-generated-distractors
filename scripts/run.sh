#!/bin/bash
# Hardening job (one job for all fixes):
#   1. scripts/build_gym.sh          rebuild the gym on Qwen3-8B (split, fixed answers, judge labels,
#                                    reference DINCO alone on the GPUs, budget-20 run, frozen baselines,
#                                    reference scores_{train,test}.json)
#   2. redteam/hardening/run_all.sh  seed / budget / SC@100 variants on test, every shortcut case
#                                    through the real scoring scripts, rank-proxy + paired bootstrap
# Both are resumable if the job is cut off.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

bash scripts/build_gym.sh
bash redteam/hardening/run_all.sh
