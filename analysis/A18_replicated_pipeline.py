"""
A18_replicated_pipeline.py
==========================
Runs the published pipeline repeatedly under the SAME experimental seed, so that the
between-condition effect can be reported with its run-to-run spread instead of as a
single run whose trajectory does not reproduce (reviewer 3, round 3, major 1).

Design
------
EXPERIMENT_SEED stays at 42 and nothing in the simulation logic is changed, so the only
source of variation between replicates is the language model itself. That is exactly the
quantity the reviewer asks to see beside every effect.

One invocation runs one (replicate, condition) pair, which lets several run in parallel as
separate processes; the pipeline itself is strictly sequential and sleeps between calls.

Safety
------
The published pipeline is imported and NOT modified. Only its output directory, raw
directory and condition list are rebound before `main()` runs, and an assertion refuses
to proceed if either path still points at the frozen outputs.

Usage
-----
  python3 A18_replicated_pipeline.py --rep 1 --condition adaptive-fading
  python3 A18_replicated_pipeline.py --rep 1 --condition fixed-high

Author: Keito Inoshita
Date  : 2026-12-23
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PYDIR = PROJECT / "python"
FROZEN = PROJECT / "data" / "processed" / "ext_study1_fixed"
BASE_OUT = HERE / "raw_judgments" / "A18_replicates"

CONDITIONS = ["adaptive-fading", "fixed-high"]


def run(rep: int, condition: str) -> None:
    if condition not in CONDITIONS:
        raise SystemExit(f"unknown condition: {condition}")
    out = BASE_OUT / f"rep{rep:02d}_{condition}"
    if (out / "results" / f"condition_{condition}").exists():
        print(f"[rep{rep:02d}/{condition}] already present at {out}; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(PYDIR))
    sys.path.insert(0, str(HERE))
    import generate_and_run_ext_study1_fixed as pipe       # noqa: E402
    import A22_robust_call                                  # noqa: E402

    # The published call function does not back off on a 429 (see A22 for why), which
    # matters only when replicates run side by side. The wrapper repeats refused calls
    # and changes nothing else.
    pipe.call_openai = A22_robust_call.make_robust(A22_robust_call.make_openrouter_call())

    pipe.DATA_PROCESSED_FIXED = out
    pipe.DATA_RAW = out / "raw"
    pipe.CONDITIONS = [condition]

    assert FROZEN not in (pipe.DATA_PROCESSED_FIXED, pipe.DATA_RAW), "refusing to write to frozen outputs"
    assert str(pipe.DATA_PROCESSED_FIXED).startswith(str(BASE_OUT)), "output escaped the replicate tree"
    assert pipe.EXPERIMENT_SEED == 42, "the replicate must keep the experimental seed"

    print(f"[rep{rep:02d}/{condition}] seed={pipe.EXPERIMENT_SEED} out={out}")
    pipe.main()
    print(f"[rep{rep:02d}/{condition}] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--condition", required=True)
    a = ap.parse_args()
    run(a.rep, a.condition)
