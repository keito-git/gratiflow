"""
A14_session_table.py
====================
Emits the per-persona, per-session supplementary table that Reviewer 3 requests
(round 2, major 3), covering all 280 stored sessions.

For each session it gives the scaffold level the controller selected, the number
of negative descriptions in the reframe turn, the latent attempt and success
draws, the session SRR under the numerator the pipeline executed, the session SRR
under the rubric-gated re-scoring, and the judge's Boolean field. Having all four
quantities side by side is what makes the divergence between Equation (1) as
written and the executed numerator checkable by a reader.

Usage
-----
  python3 A14_session_table.py            # writes results/A14_sessions.csv

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RESULTS = PROJECT / "data" / "processed" / "ext_study1_fixed" / "results"
GATED = HERE / "raw_judgments" / "A11_gated"
OUT = HERE / "results" / "A14_sessions.csv"

CONDITIONS = {"A": "adaptive-fading", "B": "fixed-high"}
PIDS = [f"P{i}" for i in range(1, 11)]

FIELDS = ["condition", "persona", "session", "scaffold_level",
          "neg_count_reframe", "did_attempt_latent", "attempt_success_latent",
          "srr_executed", "srr_gated", "judge_boolean",
          "reframe_count", "gated_events", "gated_passes"]


def gated_index() -> dict[tuple[str, str, int], dict]:
    out = {}
    for f in GATED.glob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("judge"):
            out[(r["cond"], r["pid"], r["session"])] = r
    return out


def main():
    gated = gated_index()
    rows = []
    for ck, cond in CONDITIONS.items():
        for pid in PIDS:
            recs = json.loads((RESULTS / f"condition_{cond}" / f"{pid}_sessions.json")
                              .read_text(encoding="utf-8"))
            for r in recs:
                n = r.get("neg_count_reframe") or 0
                srr_exec = round((r.get("reframe_count") or 0) / n, 6) if n else ""
                g = gated.get((ck, pid, r["session"]))
                ev = (g["judge"].get("events") or []) if g else []
                passes = sum(1 for e in ev
                             if e.get("R1") and e.get("R2") and e.get("R3"))
                srr_gated = round(min(1.0, passes / len(ev)), 6) if ev else ""
                rows.append({
                    "condition": cond, "persona": pid, "session": r["session"],
                    "scaffold_level": r.get("scaffold_level", ""),
                    "neg_count_reframe": n,
                    "did_attempt_latent": int(bool(r.get("did_attempt_gt"))),
                    "attempt_success_latent": int(bool(r.get("attempt_success_gt"))),
                    "srr_executed": srr_exec,
                    "srr_gated": srr_gated,
                    "judge_boolean": int(bool(r.get("spontaneous_reframe"))),
                    "reframe_count": r.get("reframe_count"),
                    "gated_events": len(ev) if g else "",
                    "gated_passes": passes if g else "",
                })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    scored = sum(1 for r in rows if r["srr_gated"] != "")
    print(f"{len(rows)} sessions written to {OUT}")
    print(f"  with a defined SRR (n_t > 0): {scored}")
    print(f"  executed and gated SRR differ: "
          f"{sum(1 for r in rows if r['srr_executed'] != '' and r['srr_gated'] != '' and abs(float(r['srr_executed']) - float(r['srr_gated'])) > 1e-9)}")


if __name__ == "__main__":
    main()
