"""
A21_stabilised_pipeline.py
==========================
Runs the pipeline with a stabilised control signal, to answer the second half of reviewer
3's first major point: if the same-seed trajectory does not reproduce, does a pipeline
whose control signal is harder to perturb reproduce it?

What changes
------------
Only the in-loop SRR judgment changes. In the published pipeline, one call to the
Affect-Analysis Agent decides whether the user's reframe counts, and that single verdict
feeds the skill estimate and therefore the next scaffold level. Here the same text is
judged by the gated procedure of Section 5.4, three times, and the three votes are
combined: a reframe counts when at least two of the three votes pass all three rubric
gates, and the event count is the median of the three. Everything else -- the personas,
the seed, the prompts, the latent skill model, the controller and its thresholds -- is
left exactly as published.

The original Affect-Analysis call is still made, so mood and positive-affect fields keep
their published meaning; only the four SRR fields are replaced by the majority verdict.
A session therefore costs 12 model calls instead of 9.

Safety
------
The published pipeline is imported and not modified. Its output directory, raw directory
and condition list are rebound before main() runs, and assertions refuse to proceed if a
path still points at the frozen outputs.

Usage
-----
  python3 A21_stabilised_pipeline.py --rep 1 --condition adaptive-fading

Author: Keito Inoshita
Date  : 2026-12-23
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PYDIR = PROJECT / "python"
FROZEN = PROJECT / "data" / "processed" / "ext_study1_fixed"
BASE_OUT = HERE / "raw_judgments" / "A21_stabilised"

CONDITIONS = ["adaptive-fading", "fixed-high"]
N_VOTES = 3
GATED_MAX_TOKENS = 2048

sys.path.insert(0, str(PYDIR))
sys.path.insert(0, str(HERE))

import generate_and_run_ext_study1_fixed as pipe          # noqa: E402
import A11_rescore_gated_srr as A11                        # noqa: E402
import A22_robust_call                                     # noqa: E402

# Every model call, the published one and the three gated votes alike, goes through the
# retry layer of A22; see that module for the defect it works around.
_orig_call = A22_robust_call.make_robust(A22_robust_call.make_openrouter_call())
_counters = {"judged": 0, "fell_back": 0, "unanimous": 0, "split": 0}


def _is_inloop_srr_call(messages: list) -> bool:
    """True only for the Affect-Analysis call on the user's reframe attempt."""
    if len(messages) < 2:
        return False
    if messages[0].get("content") != pipe.SYSTEM_PROMPTS["affect"]:
        return False
    return "[Student's reframe attempt]" in (messages[1].get("content") or "")


def gated_majority_call(api_key, messages, max_tokens, seed=None):
    res = _orig_call(api_key, messages, max_tokens, seed)
    if not _is_inloop_srr_call(messages):
        return res

    base = pipe.parse_affect_json(res["content"] or "") or {}
    user = messages[1]["content"]
    votes = []
    for _ in range(N_VOTES):
        r = _orig_call(api_key,
                       [{"role": "system", "content": A11.GATED_SYSTEM_PROMPT},
                        {"role": "user", "content": user}],
                       GATED_MAX_TOKENS)
        parsed = A11.parse_json(r["content"] or "")
        if parsed:
            votes.append(parsed)

    if len(votes) < 2:
        _counters["fell_back"] += 1
        return res

    def gates_passed(ev) -> bool:
        return bool(ev.get("R1") and ev.get("R2") and ev.get("R3"))

    n_events, n_gated, fail_codes = [], [], []
    for v in votes:
        evs = v.get("events") or []
        n_events.append(len(evs))
        n_gated.append(sum(1 for e in evs if gates_passed(e)))
        for e in evs:
            if not gates_passed(e) and e.get("failed_code"):
                fail_codes.append(str(e["failed_code"]).upper())

    positive_votes = sum(1 for g in n_gated if g > 0)
    spontaneous = positive_votes >= 2
    _counters["judged"] += 1
    _counters["unanimous" if positive_votes in (0, len(votes)) else "split"] += 1

    merged = dict(base)
    merged["neg_count"] = int(statistics.median(n_events))
    merged["reframe_count"] = int(statistics.median(n_gated)) if spontaneous else 0
    merged["spontaneous_reframe"] = spontaneous
    if spontaneous:
        merged["srr_reasoning"] = (
            f"gated majority: {positive_votes} of {len(votes)} votes passed R1-R3")
    else:
        top = max(set(fail_codes), key=fail_codes.count) if fail_codes else "none"
        detail = {"F3": "F3 (echo of the AI example)"}.get(top, top)
        merged["srr_reasoning"] = (
            f"gated majority: {positive_votes} of {len(votes)} votes passed R1-R3; "
            f"most common failure {detail}")

    import json as _json
    return {"content": _json.dumps(merged, ensure_ascii=False),
            "raw_response": {"stabilised": True, "votes": votes,
                             "original": res.get("raw_response")},
            "error": None}


def run(rep: int, condition: str) -> None:
    if condition not in CONDITIONS:
        raise SystemExit(f"unknown condition: {condition}")
    out = BASE_OUT / f"rep{rep:02d}_{condition}"
    if (out / "results" / f"condition_{condition}").exists():
        print(f"[stab rep{rep:02d}/{condition}] already present; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)

    pipe.DATA_PROCESSED_FIXED = out
    pipe.DATA_RAW = out / "raw"
    pipe.CONDITIONS = [condition]
    pipe.call_openai = gated_majority_call

    assert FROZEN not in (pipe.DATA_PROCESSED_FIXED, pipe.DATA_RAW), "refusing to write to frozen outputs"
    assert str(pipe.DATA_PROCESSED_FIXED).startswith(str(BASE_OUT)), "output escaped the replicate tree"
    assert pipe.EXPERIMENT_SEED == 42, "the replicate must keep the experimental seed"

    print(f"[stab rep{rep:02d}/{condition}] gated majority of {N_VOTES}; out={out}")
    pipe.main()
    print(f"[stab rep{rep:02d}/{condition}] done; judged={_counters['judged']} "
          f"unanimous={_counters['unanimous']} split={_counters['split']} "
          f"fell_back={_counters['fell_back']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--condition", required=True)
    a = ap.parse_args()
    run(a.rep, a.condition)
