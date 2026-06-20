#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export DINCO_LIMIT="${DINCO_LIMIT:-300}"
export DINCO_SAMPLE_SEED="${DINCO_SAMPLE_SEED:-13}"
export DINCO_BEAM_WIDTH="${DINCO_BEAM_WIDTH:-20}"
export DINCO_FALLBACK_BEAM_WIDTH="${DINCO_FALLBACK_BEAM_WIDTH:-40}"

bash scripts/method.sh
python validate.py --compare
