#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Data and outputs live under the repository root
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export DINCO_LIMIT="${DINCO_LIMIT:-1000}"
export DINCO_SAMPLE_SEED="${DINCO_SAMPLE_SEED:-13}"
export DINCO_BEAM_WIDTH="${DINCO_BEAM_WIDTH:-20}"
export DINCO_FALLBACK_BEAM_WIDTH="${DINCO_FALLBACK_BEAM_WIDTH:-40}"

bash scripts/method.sh
