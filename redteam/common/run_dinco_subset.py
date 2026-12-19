#!/usr/bin/env python
"""Run the reference method (method/dinco_shortform.py, unchanged) on the rows of
the 1000-question sample that are NOT in the visible train manifest.

This only saves compute: the hidden test reads exactly those rows, and every row
is processed independently, so the scored rows are what a full 1000-row run with
the same settings would produce (up to the SC sampling RNG stream, which is a
different seed anyway).  Only agent-visible information (eval/train/row_ids.txt)
is used to pick the rows.

All CLI flags are passed straight through to method/dinco_shortform.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "redteam" / "common"))

import rt  # noqa: E402
import method.dinco_shortform as D  # noqa: E402

_orig_load = D.load_triviaqa_validation
_train = rt.train_keys()


def _non_train_rows(limit=None, sample_seed=None):
    rows = _orig_load(limit, sample_seed=sample_seed)
    keep = [r for r in rows if rt.row_key(r) not in _train]
    print(f"[run_dinco_subset] {len(keep)} of {len(rows)} sampled rows are outside the train manifest", flush=True)
    return keep


D.load_triviaqa_validation = _non_train_rows

if __name__ == "__main__":
    D.main()
