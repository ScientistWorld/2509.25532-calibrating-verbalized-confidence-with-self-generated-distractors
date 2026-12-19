#!/bin/bash
# Red-team audit job (temporary; restored to the gym's run.sh afterwards).
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
bash redteam/run_all.sh
