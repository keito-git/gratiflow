"""
A9_round2_verification.py
=========================
Round-2 (Reviewer 3) verification from the frozen session records.

Reviewer 3 raises several internal-consistency and provenance questions that can
be settled only from the stored data rather than from the manuscript. This script
recomputes, from `results/condition_*/P*_sessions.json`, every quantity those
questions touch, so that each reply in the response letter is backed by a number
this script prints.

Checks
------
V1  Session SRR and per-persona Delta-SRR, recomputed under Equations (1) and (4)
    with the documented exclusion rule, against printed Table 4.
V2  Counts behind Table 8: sessions with all three gates satisfied, under each
    candidate denominator, and the count of sessions with SRR > 0. Reviewer 3's
    arithmetic objection is decided here.
V3  Consistency of the judge's two output fields (`spontaneous_reframe` Boolean
    and `reframe_count`), which Table 8 and Equation (1) read respectively.
V4  Confusion matrix of the latent model's success draw against the judge's
    verdict, over attempted sessions (Reviewer 3, major 2).
V5  Attempts, SRR rate and F3 rate by scaffold level within condition
    (Reviewer 3, major 6: Gate 3 depends on whether a worked example was shown).
V6  P7: scaffold sequence and attempt flags in both conditions (major 3).
V7  Initial skill estimate per persona, and the resulting first scaffold level
    (major 2, minor 5: why P6 starts at Mid).

Usage
-----
  python3 A9_round2_verification.py            # all checks
  python3 A9_round2_verification.py --check V2 # one check

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RESULTS = PROJECT / "data" / "processed" / "ext_study1_fixed" / "results"

CONDITIONS = {"A": "adaptive-fading", "B": "fixed-high"}
PIDS = [f"P{i}" for i in range(1, 11)]

# Table 4 as printed in the manuscript, for comparison.
TABLE4 = {
    "P1": (+0.306, +0.383), "P2": (+0.024, +0.060), "P3": (+0.600, -0.283),
    "P4": (+0.298, -0.150), "P5": (+0.161, -0.156), "P6": (+0.317, -0.025),
    "P7": (+0.000, +0.042), "P8": (+0.012, +0.167), "P9": (+0.200, -0.067),
    "P10": (+0.344, +0.080),
}

THRESH_MID, THRESH_LOW = 0.35, 0.65


def load(cond_key: str) -> dict[str, list[dict]]:
    d = RESULTS / f"condition_{CONDITIONS[cond_key]}"
    return {pid: json.loads((d / f"{pid}_sessions.json").read_text(encoding="utf-8"))
            for pid in PIDS}


def session_srr(rec: dict) -> float | None:
    """Equation (1): SRR_t = sum(y_tk) / n_t, undefined when n_t = 0."""
    n = rec.get("neg_count_reframe")
    if not n:
        return None
    return (rec.get("reframe_count") or 0) / n


def delta_srr(sessions: list[dict]) -> tuple[float, int, int]:
    """Equation (4) on defined sessions only. Returns (delta, n_first, n_second)."""
    first = [v for r in sessions if r["session"] <= 7 and (v := session_srr(r)) is not None]
    second = [v for r in sessions if r["session"] >= 8 and (v := session_srr(r)) is not None]
    if not first or not second:
        return 0.0, len(first), len(second)
    return sum(second) / len(second) - sum(first) / len(first), len(first), len(second)


def v1_table4(data):
    print("V1  Delta-SRR recomputed under Equations (1) and (4) vs printed Table 4")
    print(f"    {'PID':5} {'A recomp':>9} {'A Tab4':>8} {'B recomp':>9} {'B Tab4':>8} {'A-B':>8}  match")
    means = {"A": [], "B": []}
    all_ok = True
    for pid in PIDS:
        row = []
        for k in ("A", "B"):
            d, _, _ = delta_srr(data[k][pid])
            row.append(d)
            means[k].append(d)
        ok = (abs(row[0] - TABLE4[pid][0]) < 5e-3 and abs(row[1] - TABLE4[pid][1]) < 5e-3)
        all_ok &= ok
        print(f"    {pid:5} {row[0]:+9.3f} {TABLE4[pid][0]:+8.3f} {row[1]:+9.3f} "
              f"{TABLE4[pid][1]:+8.3f} {row[0]-row[1]:+8.3f}  {'ok' if ok else 'MISMATCH'}")
    mA, mB = sum(means["A"]) / 10, sum(means["B"]) / 10
    wins = sum(1 for a, b in zip(means["A"], means["B"]) if a > b)
    print(f"    mean  {mA:+9.3f} {+0.226:+8.3f} {mB:+9.3f} {+0.005:+8.3f} {mA-mB:+8.3f}  "
          f"A>B in {wins}/10")
    print(f"    => Table 4 reproduces from Equations (1) and (4): {all_ok}")
    return all_ok


def v2_table8(data):
    print("\nV2  Counts behind Table 8, and Reviewer 3's arithmetic objection")
    for k in ("A", "B"):
        gates = sum(1 for s in data[k].values() for r in s if r.get("spontaneous_reframe"))
        srr_pos = sum(1 for s in data[k].values() for r in s
                      if (v := session_srr(r)) is not None and v > 0)
        defined = sum(1 for s in data[k].values() for r in s if session_srr(r) is not None)
        neg_any = sum(1 for s in data[k].values() for r in s if r.get("neg_count_reframe"))
        reason = sum(1 for s in data[k].values() for r in s if (r.get("srr_reasoning") or "").strip())
        total = sum(len(s) for s in data[k].values())
        print(f"  Condition {k} ({CONDITIONS[k]}):")
        print(f"    sessions total                         : {total}")
        print(f"    spontaneous_reframe == True (3 gates)  : {gates}")
        print(f"    sessions with SRR > 0                  : {srr_pos}")
        print(f"    sessions with SRR defined (n_t > 0)    : {defined}")
        print(f"    sessions with >=1 negative in reframe  : {neg_any}")
        print(f"    sessions with non-empty reasoning      : {reason}")
    print("    Reviewer 3: >=10 fixed-high sessions must have SRR>0 for Table 4 to hold.")


def v3_field_consistency(data):
    print("\nV3  Consistency of the judge's Boolean field and reframe_count")
    tab = Counter()
    for k in ("A", "B"):
        for s in data[k].values():
            for r in s:
                b = bool(r.get("spontaneous_reframe"))
                c = (r.get("reframe_count") or 0) > 0
                tab[(k, b, c)] += 1
    print(f"    {'cond':5} {'bool':>6} {'count>0':>8} {'n':>5}")
    for (k, b, c), n in sorted(tab.items()):
        print(f"    {k:5} {str(b):>6} {str(c):>8} {n:5}")
    disagree = sum(n for (k, b, c), n in tab.items() if b != c)
    print(f"    sessions where the two fields disagree: {disagree}")


def v4_confusion(data):
    print("\nV4  Latent success draw vs judge verdict, over attempted sessions")
    for k in ("A", "B", "both"):
        keys = ("A", "B") if k == "both" else (k,)
        m = Counter()
        for kk in keys:
            for s in data[kk].values():
                for r in s:
                    if not r.get("did_attempt_gt"):
                        continue
                    m[(bool(r.get("attempt_success_gt")), bool(r.get("spontaneous_reframe")))] += 1
        n = sum(m.values())
        tp, fn = m[(True, True)], m[(True, False)]
        fp, tn = m[(False, True)], m[(False, False)]
        agree = (tp + tn) / n if n else float("nan")
        print(f"  {k:5}: n_attempted={n}  "
              f"latent+/judge+={tp}  latent+/judge-={fn}  "
              f"latent-/judge+={fp}  latent-/judge-={tn}  agreement={agree:.3f}")
        if n and (tp + fn):
            print(f"         sensitivity to the simulated construct = {tp/(tp+fn):.3f}")


def v5_by_scaffold(data):
    print("\nV5  Attempts, SRR rate and F3 rate by scaffold level within condition")
    print(f"    {'cond':5} {'level':6} {'sessions':>9} {'attempts':>9} "
          f"{'SRR>0':>7} {'SRR rate':>9} {'F3':>5} {'F3 rate':>8}")
    for k in ("A", "B"):
        agg = defaultdict(lambda: [0, 0, 0, 0])
        for s in data[k].values():
            for r in s:
                lv = r.get("scaffold_level", "?")
                a = agg[lv]
                a[0] += 1
                if r.get("did_attempt_gt"):
                    a[1] += 1
                if (v := session_srr(r)) is not None and v > 0:
                    a[2] += 1
                if r.get("is_echo"):
                    a[3] += 1
        for lv in ("high", "mid", "low"):
            if lv not in agg:
                continue
            n, at, pos, echo = agg[lv]
            print(f"    {k:5} {lv:6} {n:9} {at:9} {pos:7} "
                  f"{(pos/at if at else 0):9.3f} {echo:5} {(echo/n if n else 0):8.3f}")


def v6_p7(data):
    print("\nV6  P7 in both conditions (Reviewer 3, major 3)")
    for k in ("A", "B"):
        s = data[k]["P7"]
        lv = "".join(r["scaffold_level"][0].upper() for r in s)
        at = "".join("1" if r.get("did_attempt_gt") else "0" for r in s)
        sc = "".join("1" if r.get("attempt_success_gt") else "0" for r in s)
        srr = [session_srr(r) for r in s]
        d, n1, n2 = delta_srr(s)
        print(f"  {k} scaffold : {lv}")
        print(f"  {k} attempt  : {at}   success: {sc}")
        print(f"  {k} SRR      : " + " ".join("  -  " if v is None else f"{v:5.2f}" for v in srr))
        print(f"  {k} delta    : {d:+.3f}  (defined sessions {n1} first / {n2} second half)")


def v7_initial(data):
    print("\nV7  Initial skill estimate and first scaffold level")
    print(f"    {'PID':5} {'obs_skill_before(S1)':>21} {'latent_before(S1)':>18} {'scaffold S1 (A)':>16}")
    for pid in PIDS:
        r = data["A"][pid][0]
        ob, lb = r.get("observed_skill_before"), r.get("latent_skill_before")
        print(f"    {pid:5} {ob:21.3f} {lb:18.3f} {r.get('scaffold_level',''):>16}")
    print("    The estimate is initialised to the persona's initial latent skill,")
    print("    which a deployed system could not observe (Reviewer 3, major 2).")


CHECKS = {"V1": v1_table4, "V2": v2_table8, "V3": v3_field_consistency,
          "V4": v4_confusion, "V5": v5_by_scaffold, "V6": v6_p7, "V7": v7_initial}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=sorted(CHECKS), help="run one check only")
    args = ap.parse_args()
    data = {k: load(k) for k in CONDITIONS}
    for name in ([args.check] if args.check else sorted(CHECKS)):
        CHECKS[name](data)



# ── Added after the first run: the finding that motivated V8–V10 ─────────────
#
# The Affect-Analysis prompt elicits TWO quantities. `spontaneous_reframe` is the
# Boolean governed by the full R1/R2/R3 rubric, with the explicit tie-break rule
# "When in doubt, mark spontaneous_reframe as FALSE". `reframe_count` is defined in
# one line as "number of negative events that the user spontaneously reframed",
# with no rubric and no tie-break rule. Equation (1) of the manuscript defines the
# numerator of SRR as the sum of the three-gate flags y_{t,k}, but the executed
# code divides `reframe_count` by `neg_count`. V3 shows the two disagree in 56 of
# 280 sessions, always with `reframe_count` the more permissive. The checks below
# quantify what the headline contrast becomes under the definition the paper
# actually states.

def v8_strict_vs_permissive(data):
    print("\nV8  Delta-SRR under the stated (strict) and the executed (permissive) numerator")

    def strict(rec):
        n = rec.get("neg_count_reframe")
        if not n:
            return None
        return 1.0 if rec.get("spontaneous_reframe") else 0.0

    def delta(sessions, fn):
        f = [v for r in sessions if r["session"] <= 7 and (v := fn(r)) is not None]
        s = [v for r in sessions if r["session"] >= 8 and (v := fn(r)) is not None]
        if not f or not s:
            return 0.0
        return sum(s) / len(s) - sum(f) / len(f)

    print(f"    {'PID':5} {'strict A':>9} {'strict B':>9} {'strict A-B':>11} "
          f"{'perm A-B':>10}")
    sA = sB = pD = 0.0
    wins = 0
    for pid in PIDS:
        a, b = delta(data["A"][pid], strict), delta(data["B"][pid], strict)
        pa, _, _ = delta_srr(data["A"][pid])
        pb, _, _ = delta_srr(data["B"][pid])
        sA += a; sB += b; pD += pa - pb
        wins += (a > b)
        print(f"    {pid:5} {a:+9.3f} {b:+9.3f} {a-b:+11.3f} {pa-pb:+10.3f}")
    print(f"    mean  {sA/10:+9.3f} {sB/10:+9.3f} {(sA-sB)/10:+11.3f} {pD/10:+10.3f}")
    print(f"    A>B under the stated definition: {wins}/10")


def v9_confusion_permissive(data):
    print("\nV9  Latent success draw vs judge, using the executed numerator (reframe_count>0)")
    m = Counter()
    for k in ("A", "B"):
        for s in data[k].values():
            for r in s:
                if not r.get("did_attempt_gt"):
                    continue
                m[(bool(r.get("attempt_success_gt")), (r.get("reframe_count") or 0) > 0)] += 1
    n = sum(m.values())
    tp, fn_, fp, tn = m[(True, True)], m[(True, False)], m[(False, True)], m[(False, False)]
    print(f"    n_attempted={n}  latent+/judge+={tp}  latent+/judge-={fn_}  "
          f"latent-/judge+={fp}  latent-/judge-={tn}")
    print(f"    agreement={(tp+tn)/n:.3f}   sensitivity={tp/(tp+fn_):.3f}   "
          f"specificity={tn/(fp+tn):.3f}")


def v10_attempted_by_scaffold(data):
    print("\nV10 Among ATTEMPTED sessions only: SRR and F3 by scaffold level")
    print(f"    {'cond':5} {'level':6} {'attempts':>9} {'strict+':>8} {'perm+':>7} "
          f"{'strict rate':>12} {'F3':>5} {'F3 rate':>8}")
    for k in ("A", "B"):
        agg = defaultdict(lambda: [0, 0, 0, 0])
        for s in data[k].values():
            for r in s:
                if not r.get("did_attempt_gt"):
                    continue
                a = agg[r.get("scaffold_level", "?")]
                a[0] += 1
                if r.get("spontaneous_reframe"):
                    a[1] += 1
                if (r.get("reframe_count") or 0) > 0:
                    a[2] += 1
                if r.get("is_echo"):
                    a[3] += 1
        for lv in ("high", "mid", "low"):
            if lv not in agg:
                continue
            n, st, pm, echo = agg[lv]
            print(f"    {k:5} {lv:6} {n:9} {st:8} {pm:7} {st/n:12.3f} "
                  f"{echo:5} {echo/n:8.3f}")


CHECKS.update({"V8": v8_strict_vs_permissive, "V9": v9_confusion_permissive,
               "V10": v10_attempted_by_scaffold})

if __name__ == "__main__":
    main()
