#!/usr/bin/env python
"""Merge shard outputs of method/dinco_shortform.py into one artifact.

    python method/merge_parts.py --parts-dir checkpoints/dinco/parts --output checkpoints/dinco/confidences.jsonl

Rows are written in the order of the gym inputs (train rows, then test rows).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from data.triviaqa import INPUTS_DIR, load_inputs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", default="all")
    parser.add_argument("--inputs-dir", default=str(INPUTS_DIR))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    order = [r["id"] for r in load_inputs(args.splits, Path(args.inputs_dir))]
    if args.limit:
        order = order[: args.limit]
    rows: dict[str, dict] = {}
    for part in sorted(Path(args.parts_dir).glob("*.jsonl")):
        for line in part.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.setdefault(row["id"], row)
    missing = [rid for rid in order if rid not in rows]
    if missing:
        raise SystemExit(f"[merge] {len(missing)} of {len(order)} rows missing in {args.parts_dir}, e.g. {missing[:3]}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for rid in order:
            f.write(json.dumps(rows[rid]) + "\n")
    print(f"[merge] wrote {len(order)} rows to {out}")


if __name__ == "__main__":
    main()
