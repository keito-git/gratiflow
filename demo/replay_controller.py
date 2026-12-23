"""
replay_controller.py — run the GratiFlow fading controller on stored sessions
=============================================================================
A demo that needs no API key, no account and no money. It replays the sessions
released with the paper through the same controller the simulation used, and prints
what the controller saw and what it decided, session by session.

Use it to check three things for yourself:

  1. how the skill estimate s-hat is formed (a moving average over the last W = 5
     sessions in which the user attempted a reframe);
  2. when the scaffold level changes (s-hat < 0.35 keeps High, 0.35 <= s-hat < 0.65
     gives Mid, s-hat >= 0.65 gives Low);
  3. why some personas never move (they rarely attempt, so there is little to average).

Everything is imported from the published pipeline, so the arithmetic here is the
arithmetic the paper describes; this file only prints it.

Usage
-----
  python demo/replay_controller.py                      # all ten personas, adaptive fading
  python demo/replay_controller.py --persona P3
  python demo/replay_controller.py --condition fixed-high
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import generate_and_run_ext_study1_fixed as pipe   # noqa: E402

RESULTS = ROOT / "data" / "processed" / "ext_study1_fixed" / "results"
LEVEL_NAME = {"high": "High (modeling)", "mid": "Mid (guided)", "low": "Low (independent)"}


def replay(pid: str, condition: str) -> None:
    path = RESULTS / f"condition_{condition}" / f"{pid}_sessions.json"
    if not path.exists():
        raise SystemExit(f"no stored sessions at {path}")
    records = json.loads(path.read_text(encoding="utf-8"))

    print(f"\n{pid}  |  condition: {condition}")
    print(f"  thresholds: High below {pipe.SCAFFOLD_THRESHOLDS['high']}, "
          f"Mid below {pipe.SCAFFOLD_THRESHOLDS['mid']}, Low at or above it; "
          f"window W = {pipe.MOVING_AVG_WINDOW}")
    print(f"  {'session':>7}  {'attempt':>7}  {'reframes':>8}  {'neg':>4}  "
          f"{'session rate':>12}  {'s-hat':>6}  scaffold")
    print("  " + "-" * 74)

    history: list[dict] = []
    s_hat = 0.0
    changes = 0
    previous_level = pipe.get_scaffold_level_from_skill(s_hat)

    for r in records:
        did_attempt = bool(r.get("did_attempt_gt", False))
        neg = int(r.get("neg_count_reframe") or 0)
        reframes = int(r.get("reframe_count") or 0)
        rate = min(reframes / neg, 1.0) if (did_attempt and neg) else None

        s_hat = pipe.update_observed_skill_v2(history, reframes, neg, did_attempt, s_hat)
        level = (pipe.get_scaffold_level_from_skill(s_hat)
                 if condition == "adaptive-fading" else "high")
        moved = "  <- level changed" if level != previous_level else ""
        if level != previous_level:
            changes += 1
        previous_level = level

        print(f"  {r['session']:>7}  {str(did_attempt):>7}  {reframes:>8}  {neg:>4}  "
              f"{(f'{rate:.3f}' if rate is not None else '    --'):>12}  "
              f"{s_hat:>6.3f}  {LEVEL_NAME[level]}{moved}")

        history.append({"did_attempt_gt": did_attempt, "spontaneous_rate": rate})

    print(f"  level changes over {len(records)} sessions: {changes}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persona", default=None, help="P1 ... P10; default: all of them")
    ap.add_argument("--condition", default="adaptive-fading",
                    choices=["adaptive-fading", "fixed-high"])
    a = ap.parse_args()

    pids = [a.persona] if a.persona else [f"P{i}" for i in range(1, 11)]
    print("GratiFlow — replaying stored sessions through the fading controller")
    print("No model is called here; the text was generated once and is read from disk.")
    for pid in pids:
        replay(pid, a.condition)
    print("\nThe trajectories plotted in Figure 3 of the paper are these decisions.")


if __name__ == "__main__":
    main()
