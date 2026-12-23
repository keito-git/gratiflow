"""
run_one_session.py — run one GratiFlow session against a language model
=======================================================================
A demo that shows the four agents working on one session, end to end: the user's journal
entry, the Savoring Agent's reply, the Reframing-Coach Agent at the chosen scaffold level,
the user's own reframe attempt, the Affect-Analysis Agent's SRR judgment under the rubric,
and the Curriculum-Progress Agent's summary.

This one calls a model, so it needs a key and it costs money. One session is nine calls,
which came to roughly US$0.01 at the prices we paid. Set your key first:

    export OPENAI_API_KEY=sk-...

If you would rather spend nothing, run demo/replay_controller.py instead: it replays the
sessions released with the paper and needs no key.

Usage
-----
  python demo/run_one_session.py                        # P5, adaptive fading, session 1
  python demo/run_one_session.py --persona P1 --scaffold mid
  python demo/run_one_session.py --persona P7 --session 8

What you are looking at
-----------------------
The user turns are produced by a synthetic persona, not by a person. The paper is a design
and simulation study, and no human took part in it. The scaffold level decides how much the
coach gives away: a worked example at High, partial hints at Mid, a question alone at Low.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import generate_and_run_ext_study1_fixed as pipe   # noqa: E402
from latent_skill_model import (                   # noqa: E402
    compute_attempt_probability,
    compute_attempt_success_probability,
)

RULE = "-" * 78


def show(title: str, body: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")
    print((body or "(empty)").strip())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", default="P5", help="P1 ... P10")
    ap.add_argument("--scaffold", default=None, choices=["high", "mid", "low"],
                    help="force a level; by default the controller chooses it")
    ap.add_argument("--session", type=int, default=1, help="session number, 1-14")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    personas = {p["id"]: p for p in pipe.PERSONAS_FIXED}
    if a.persona not in personas:
        raise SystemExit(f"unknown persona {a.persona}; choose from {sorted(personas)}")
    persona = personas[a.persona]

    api_key = pipe.load_api_key()
    rng = random.Random(a.seed)

    latent = float(persona["latent_skill_0"])
    # If a level is forced, hand the controller a skill estimate that selects it.
    observed = {"high": 0.0, "mid": 0.5, "low": 0.9}[a.scaffold] if a.scaffold else latent
    level = pipe.get_scaffold_level_from_skill(observed)

    p_attempt = compute_attempt_probability(latent, persona["p_attempt_base"], level)
    did_attempt = rng.random() < p_attempt
    p_success = compute_attempt_success_probability(latent)
    success = did_attempt and rng.random() < p_success
    neg_count = max(1, int(round(persona["negativity_tendency"])))

    print("GratiFlow — one simulated session")
    print(f"  persona        : {persona['id']} ({persona.get('label', '')})")
    print(f"  latent skill   : {latent:.2f}   (a property of the simulated user, not observed)")
    print(f"  scaffold level : {level}" + ("  [forced]" if a.scaffold else "  [chosen by the controller]"))
    print(f"  attempt drawn  : {did_attempt} (p = {p_attempt:.2f}), "
          f"success drawn: {success} (p = {p_success:.2f})")
    print(f"  calling {pipe.MODEL} nine times ...")

    record, _ = pipe.run_loop_session(
        api_key=api_key, persona=persona, session_num=a.session, latent_skill=latent,
        did_attempt=did_attempt, attempt_success=success, neg_count_sampled=neg_count,
        previous_summary="", session_history=[], current_observed_skill=observed,
        condition="fixed-high" if a.scaffold == "high" else "adaptive-fading", rng=rng)

    show("1. User journal entry (synthetic persona)", record.get("journal_entry", ""))
    show("2. Savoring Agent", record.get("savoring_response", ""))
    show("3. User savoring reply (synthetic persona)", record.get("savoring_reply", ""))
    show(f"4. Reframing-Coach Agent — {record.get('scaffold_level')} scaffolding",
         record.get("reframing_response", ""))
    show("5. User reframe attempt (synthetic persona)", record.get("reframe_attempt", ""))

    print(f"\n{RULE}\n6. Affect-Analysis Agent — SRR judgment\n{RULE}")
    print(f"  negative events found      : {record.get('neg_count_reframe')}")
    print(f"  reframes counted (gated)   : {record.get('reframe_count')}")
    print(f"  spontaneous reframe        : {record.get('spontaneous_reframe')}")
    rate = record.get("spontaneous_rate")
    print(f"  session SRR                : {rate:.3f}" if rate is not None
          else "  session SRR                : -- (no negative event to score)")
    print(f"  judge's reasoning          : {str(record.get('srr_reasoning'))[:300]}")

    show("7. SRR-Feedback Agent — what the user is told",
         record.get("srr_feedback_response", ""))
    show("8. Curriculum-Progress Agent — session summary and bridge",
         record.get("curriculum_response", ""))

    print(f"\n{RULE}")
    print("The SRR of this session enters the moving average that sets the next scaffold")
    print("level. demo/replay_controller.py shows that arithmetic over all 14 sessions.")
    out = ROOT / "demo" / "last_session.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Full record written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
