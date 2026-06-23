#!/bin/bash
# Evaluate the visible train slice of the benchmark.
#
# Mirrors scripts/evaluate.sh's artifact contract: pass a JSONL file with
# generated answers, aliases, and one or more *_confidence fields. The script
# scores every confidence field it finds and writes scoring/scores_train.json.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

INPUT="${1:-checkpoints/dinco/triviaqa_outputs.jsonl}"
python eval/train/evaluate.py --input "$INPUT" --output scoring/scores_train.json
