"""
A13_runtorun_replicate.py
=========================
Re-runs one experimental condition under identical seeds, to quantify how much of
the between-condition difference is run-to-run variation rather than scaffolding.

Why this exists
---------------
Reviewer 3 (round 2, major 3) notes that P7 received an identical scaffold
sequence in both conditions -- High in all 14 sessions -- yet its Delta-SRR
differs between them, because the latent draw stream is keyed per condition and
is therefore not paired (the root cause of correction C1). The reviewer asks for
the non-scaffold variation to be quantified, suggesting a re-run of one condition
with the same seed, and for the null-calibration claim to be qualified otherwise.

Two of the three sources of such variation are already measured: the design
difference between paired and unpaired latent draws moves the seed-level estimate
from +0.0807 to +0.0993 (A2), and re-scoring under a second judge seed moves the
corrected contrast from +0.117 to +0.192 (A11). What remains unmeasured is text
generation, which this script supplies by replaying the adaptive-fading condition
with EXPERIMENT_SEED unchanged.

Safety
------
The published pipeline is imported and NOT modified. Only its output directory and
its condition list are rebound before `main()` runs, so the frozen outputs under
data/processed/ext_study1_fixed/ are never written to. Nothing in the simulation
logic differs from the run that produced the submitted results.

Usage
-----
  python3 A13_runtorun_replicate.py --task run       # calls the API
  python3 A13_runtorun_replicate.py --task analyse   # no API

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PYDIR = PROJECT / "python"
ORIGINAL = PROJECT / "data" / "processed" / "ext_study1_fixed"
REPLICATE = HERE / "raw_judgments" / "A13_replicate"
OUT = HERE / "results" / "A13_runtorun.json"

CONDITION = "adaptive-fading"
PIDS = [f"P{i}" for i in range(1, 11)]


def session_srr(rec: dict) -> float | None:
    """Equation (1) as the published pipeline computed it, for a like-for-like
    comparison between the two runs of the same condition."""
    n = rec.get("neg_count_reframe")
    if not n:
        return None
    return (rec.get("reframe_count") or 0) / n


def delta(recs: list[dict]) -> float | None:
    first = [v for r in recs if r["session"] <= 7 and (v := session_srr(r)) is not None]
    second = [v for r in recs if r["session"] >= 8 and (v := session_srr(r)) is not None]
    if not first or not second:
        return None
    return sum(second) / len(second) - sum(first) / len(first)


def task_run():
    sys.path.insert(0, str(PYDIR))
    import generate_and_run_ext_study1_fixed as pipe

    # Rebind the output location and the condition list. The pipeline resolves
    # both as module globals at call time, so no pipeline source is edited.
    REPLICATE.mkdir(parents=True, exist_ok=True)
    pipe.DATA_PROCESSED_FIXED = REPLICATE
    pipe.DATA_RAW = REPLICATE / "raw"
    pipe.CONDITIONS = [CONDITION]
    assert ORIGINAL not in (pipe.DATA_PROCESSED_FIXED, pipe.DATA_RAW), "frozen path rebound"
    print(f"replicating condition {CONDITION!r} with EXPERIMENT_SEED="
          f"{pipe.EXPERIMENT_SEED}, output -> {REPLICATE}")
    pipe.main()


def task_analyse():
    rep_dir = REPLICATE / "results" / f"condition_{CONDITION}"
    orig_dir = ORIGINAL / "results" / f"condition_{CONDITION}"
    if not rep_dir.exists():
        raise SystemExit(f"replicate not found: {rep_dir}; run --task run first")

    print(f"{'PID':5}{'original':>10}{'replicate':>11}{'difference':>12}")
    rows, diffs = {}, []
    for pid in PIDS:
        o = json.loads((orig_dir / f"{pid}_sessions.json").read_text(encoding="utf-8"))
        r = json.loads((rep_dir / f"{pid}_sessions.json").read_text(encoding="utf-8"))
        do, dr = delta(o), delta(r)
        if do is None or dr is None:
            print(f"{pid:5}{'-':>10}{'-':>11}{'undefined':>12}")
            continue
        rows[pid] = {"original": do, "replicate": dr, "difference": dr - do}
        diffs.append(dr - do)
        print(f"{pid:5}{do:+10.3f}{dr:+11.3f}{dr-do:+12.3f}")

    n = len(diffs)
    mean = sum(diffs) / n
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5 if n > 1 else float("nan")
    mad = sum(abs(d) for d in diffs) / n
    print(f"\nrun-to-run difference in Delta-SRR, same condition and same seed (n={n}):")
    print(f"  mean   {mean:+.3f}")
    print(f"  SD     {sd:.3f}")
    print(f"  mean |difference|  {mad:.3f}")
    print(f"  max |difference|   {max(abs(d) for d in diffs):.3f}")
    print("\nFor comparison, the corrected between-condition contrast is +0.117 to")
    print("+0.192 across judge scoring passes (A11).")

    # how often the scaffold trace itself differed
    same_trace = 0
    for pid in PIDS:
        o = json.loads((orig_dir / f"{pid}_sessions.json").read_text(encoding="utf-8"))
        r = json.loads((rep_dir / f"{pid}_sessions.json").read_text(encoding="utf-8"))
        so = [x.get("scaffold_level") for x in o]
        sr = [x.get("scaffold_level") for x in r]
        same_trace += (so == sr)
    print(f"\nscaffold trace identical between runs: {same_trace}/{len(PIDS)} personas")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(
        {"condition": CONDITION, "per_persona": rows,
         "mean_difference": mean, "sd_difference": sd,
         "mean_abs_difference": mad,
         "identical_scaffold_traces": same_trace, "n_personas": len(PIDS)},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["run", "analyse"], required=True)
    args = ap.parse_args()
    (task_run if args.task == "run" else task_analyse)()


if __name__ == "__main__":
    main()
