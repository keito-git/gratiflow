"""
A25_replication_analysis.py — what reproduces across runs of the full pipeline
==============================================================================
Reviewer 3, round 3, major 1: the single full-pipeline run cannot carry the
between-condition claim unless the run itself reproduces. This script answers that
from two sets of replicates:

  E1a  five replicates of the published pipeline, same seed, same prompts
       (raw_judgments/A18_replicates/)
  E1b  five replicates with the in-loop SRR verdict replaced by a gated majority
       of three judgments (raw_judgments/A21_stabilised/)

Everything is recomputed with the pre-committed definition of the published code:
    delta-SRR = mean(SRR, sessions 8-14) - mean(SRR, sessions 1-7),
sessions with no negative event excluded. The function below is a transcription of
compute_summary_fixed(); the frozen run is read as run 0 and never rewritten.

Outputs results/A25_replication.json.
"""

from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / "data" / "processed" / "ext_study1_fixed" / "results"
HERE = Path(__file__).resolve().parent
A18 = HERE / "raw_judgments" / "A18_replicates"
A21 = HERE / "raw_judgments" / "A21_stabilised"
OUT = HERE / "results" / "A25_replication.json"

PIDS = [f"P{i}" for i in range(1, 11)]
CONDS = ["adaptive-fading", "fixed-high"]


# ── the published definition, transcribed ────────────────────────────────────

def srr_window(sessions: list, start: int, end: int) -> float:
    subset = [s for s in sessions
              if start <= s["session"] <= end
              and (s.get("neg_count_reframe", 0) > 0 or s.get("neg_count_entry", 0) > 0)
              and s.get("spontaneous_rate") is not None]
    if not subset:
        return float("nan")
    return sum(s["spontaneous_rate"] for s in subset) / len(subset)


def delta_srr(sessions: list) -> float:
    early, late = srr_window(sessions, 1, 7), srr_window(sessions, 8, 14)
    if math.isnan(early) or math.isnan(late):
        return float("nan")
    return late - early


# ── loading ──────────────────────────────────────────────────────────────────

def load_run(results_dir: Path, conds: list[str] | None = None) -> dict | None:
    """Return {cond: {pid: sessions}} or None if the run is not complete.

    A replicate directory holds one condition only, so the caller says which.
    """
    run = {}
    for cond in (conds or CONDS):
        d = results_dir / f"condition_{cond}"
        if not d.is_dir():
            return None
        cond_data = {}
        for pid in PIDS:
            f = d / f"{pid}_sessions.json"
            if not f.exists():
                return None
            sessions = json.loads(f.read_text(encoding="utf-8"))
            if len(sessions) != 14:
                return None
            cond_data[pid] = sessions
        run[cond] = cond_data
    return run


def collect(base: Path) -> dict[str, dict]:
    """A replicate is complete only when both of its condition directories are."""
    runs = {}
    if not base.is_dir():
        return runs
    for rep in sorted({p.name.split("_")[0] for p in base.iterdir() if p.is_dir()}):
        merged = {}
        ok = True
        for cond in CONDS:
            d = base / f"{rep}_{cond}" / "results"
            part = load_run(d, [cond]) if d.is_dir() else None
            if part is None or cond not in part:
                ok = False
                break
            merged[cond] = part[cond]
        if ok:
            runs[rep] = merged
    return runs


# ── per-run quantities ───────────────────────────────────────────────────────

def run_report(run: dict) -> dict:
    per_persona = {}
    for pid in PIDS:
        da = delta_srr(run["adaptive-fading"][pid])
        db = delta_srr(run["fixed-high"][pid])
        per_persona[pid] = {
            "delta_A": None if math.isnan(da) else da,
            "delta_B": None if math.isnan(db) else db,
            "A_minus_B": None if (math.isnan(da) or math.isnan(db)) else da - db,
        }
    das = [v["delta_A"] for v in per_persona.values() if v["delta_A"] is not None]
    dbs = [v["delta_B"] for v in per_persona.values() if v["delta_B"] is not None]
    diffs = [v["A_minus_B"] for v in per_persona.values() if v["A_minus_B"] is not None]

    traj, moved = {}, 0
    for pid in PIDS:
        levels = [s.get("scaffold_level") for s in run["adaptive-fading"][pid]]
        traj[pid] = levels
        if len(set(levels)) > 1:
            moved += 1

    return {
        "per_persona": per_persona,
        "mean_delta_A": st.mean(das) if das else None,
        "mean_delta_B": st.mean(dbs) if dbs else None,
        "mean_A_minus_B": st.mean(diffs) if diffs else None,
        "n_personas_A_gt_B": sum(1 for d in diffs if d > 0),
        "n_personas_scored": len(diffs),
        "trajectories": traj,
        "n_personas_level_changed": moved,
    }


def spread(reports: list[dict], key: str) -> dict:
    vals = [r[key] for r in reports if r[key] is not None]
    if len(vals) < 2:
        return {"n": len(vals), "values": vals}
    return {"n": len(vals), "values": vals, "mean": st.mean(vals),
            "sd": st.stdev(vals), "min": min(vals), "max": max(vals),
            "range": max(vals) - min(vals)}


def trajectory_agreement(reports: list[dict], frozen: dict | None) -> dict:
    """How often a persona's 14-level sequence repeats."""
    out = {"identical_to_frozen": {}, "identical_across_replicates": {},
           "pairwise_mean_session_match": None}
    if not reports:
        return out
    for pid in PIDS:
        seqs = [r["trajectories"][pid] for r in reports]
        out["identical_across_replicates"][pid] = len(set(map(tuple, seqs))) == 1
        if frozen is not None:
            f = frozen["trajectories"][pid]
            out["identical_to_frozen"][pid] = sum(1 for s in seqs if s == f)
    matches, total = 0, 0
    for pid in PIDS:
        seqs = [r["trajectories"][pid] for r in reports]
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                matches += sum(1 for a, b in zip(seqs[i], seqs[j]) if a == b)
                total += len(seqs[i])
    out["pairwise_mean_session_match"] = matches / total if total else None
    return out


def analyse(name: str, base: Path, frozen_report: dict | None) -> dict:
    runs = collect(base)
    reports = {rep: run_report(r) for rep, r in runs.items()}
    rl = list(reports.values())
    persona_sd = {}
    for pid in PIDS:
        vals = [r["per_persona"][pid]["A_minus_B"] for r in rl
                if r["per_persona"][pid]["A_minus_B"] is not None]
        persona_sd[pid] = {"n": len(vals),
                           "mean": st.mean(vals) if vals else None,
                           "sd": st.stdev(vals) if len(vals) > 1 else None}
    return {
        "name": name,
        "n_complete_replicates": len(runs),
        "replicates": reports,
        "across_runs": {
            "mean_A_minus_B": spread(rl, "mean_A_minus_B"),
            "mean_delta_A": spread(rl, "mean_delta_A"),
            "mean_delta_B": spread(rl, "mean_delta_B"),
            "n_personas_level_changed": spread(rl, "n_personas_level_changed"),
            "n_personas_A_gt_B": spread(rl, "n_personas_A_gt_B"),
        },
        "per_persona_A_minus_B": persona_sd,
        "trajectory_agreement": trajectory_agreement(rl, frozen_report),
    }


def main() -> None:
    frozen_run = load_run(FROZEN)
    frozen = run_report(frozen_run) if frozen_run else None

    report = {
        "definition": "delta-SRR = mean(SRR, sessions 8-14) - mean(SRR, sessions 1-7); "
                      "sessions with no negative event excluded",
        "frozen_run": frozen,
        "E1a_published_pipeline": analyse("E1a", A18, frozen),
        "E1b_stabilised_signal": analyse("E1b", A21, frozen),
    }
    a, b = report["E1a_published_pipeline"], report["E1b_stabilised_signal"]
    sa = a["across_runs"]["mean_A_minus_B"].get("sd")
    sb = b["across_runs"]["mean_A_minus_B"].get("sd")
    report["comparison"] = {
        "sd_E1a": sa, "sd_E1b": sb,
        "ratio_E1b_over_E1a": (sb / sa) if (sa and sb) else None,
        "frozen_mean_A_minus_B": frozen["mean_A_minus_B"] if frozen else None,
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"frozen run            : A-B = {frozen['mean_A_minus_B']:+.4f}, "
          f"{frozen['n_personas_level_changed']}/10 personas changed level"
          if frozen else "frozen run            : not found")
    for key in ("E1a_published_pipeline", "E1b_stabilised_signal"):
        r = report[key]
        s = r["across_runs"]["mean_A_minus_B"]
        print(f"{r['name']:4s} complete replicates: {r['n_complete_replicates']}")
        if s.get("n", 0) >= 2:
            print(f"      A-B across runs : mean {s['mean']:+.4f}, SD {s['sd']:.4f}, "
                  f"range [{s['min']:+.4f}, {s['max']:+.4f}]")
            print(f"      level changes   : {r['across_runs']['n_personas_level_changed']['values']}")
            print(f"      trajectory match: "
                  f"{r['trajectory_agreement']['pairwise_mean_session_match']:.3f} of sessions")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
