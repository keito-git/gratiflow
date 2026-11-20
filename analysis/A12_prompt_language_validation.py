"""
A12_prompt_language_validation.py
=================================
Validates the DEPLOYED judge prompt (Appendix A.5) on the same N = 70 items used
to validate the instrument prompt (Appendix A.8), in both English and Japanese.

Why this exists
---------------
Reviewer 3 (round 2, major 4a) observes that every reported measurement property
of SRR -- the kappa of 0.430 and the N = 300 corpus results -- was obtained with
the instrument-validation prompt of Appendix A.8, applied to English items, while
every simulation SRR was produced by the deployed Affect-Analysis prompt of
Appendix A.5, applied to Japanese text. The two prompts differ in rubric wording,
worked examples and the F4/F5 code assignment. The validation therefore
characterises a judge that never scored a simulation session.

This script closes that gap by filling in the missing cells of a prompt x
language design on the same items and the same reference labels:

    prompt A.8 x English  -> published (kappa = 0.430)
    prompt A.8 x Japanese -> computed here
    prompt A.5 x English  -> computed here
    prompt A.5 x Japanese -> computed here  (the deployed condition)

Japanese renderings are the reference translations already prepared for the
second annotator (translations_ja.json), so no new translation is introduced.

Usage
-----
  python3 A12_prompt_language_validation.py --task score
  python3 A12_prompt_language_validation.py --task analyse

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from A11_rescore_gated_srr import (call_openai, load_key, parse_json, MODEL,
                                   GATED_SYSTEM_PROMPT)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
VAL = PROJECT / "data" / "processed" / "srr_human_validation"
TEX = HERE.parent / "03_manuscript" / "main_jaihc.tex"
RAW = HERE / "raw_judgments" / "A12_prompt_lang"
OUT = HERE / "results" / "A12_prompt_language.json"

CELLS = [("A5", "en"), ("A5", "ja"), ("A8", "en"), ("A8", "ja"),
         ("GATED", "en"), ("GATED", "ja")]
LABELS = {"A5": "affect", "A8": "llm-judge"}

# The gated judge of A11 is a third prompt, and it produces the corrected primary
# result, so its own agreement with the human reference labels has to be measured
# on the same items. It expects the AI turn that Gate 3 tests for an echo; corpus
# items have none, so that slot is empty and Gate 3 rests on the text alone.


def prompt_text(which: str) -> str:
    """The frozen prompt as printed in the appendix, used verbatim."""
    if which == "GATED":
        return GATED_SYSTEM_PROMPT
    tex = TEX.read_text(encoding="utf-8")
    m = re.search(r"\\begin\{Verbatim\}\[[^\]]*label=" + LABELS[which]
                  + r"\]\n(.*?)\\end\{Verbatim\}", tex, re.S)
    if not m:
        raise SystemExit(f"prompt block for {which} not found")
    return m.group(1)


def items() -> list[dict]:
    with (VAL / "annotation_sheet_filled_r2_clarified.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    ja = {r["id"]: r for r in json.loads((VAL / "translations_ja.json")
                                         .read_text(encoding="utf-8"))}
    for r in rows:
        t = ja.get(r["id"], {})
        r["context_ja"] = t.get("context_ja", "")
        r["candidate_ja"] = t.get("candidate_ja", "")
    return rows


def user_message(item: dict, lang: str) -> str:
    if lang == "en":
        ctx, cand = item["context"], item["candidate_text"]
        return (f"### Context (the negative situation)\n{ctx}\n\n"
                f"### Candidate text (judge only this)\n{cand}\n")
    return (f"### 文脈（否定的な状況）\n{item['context_ja']}\n\n"
            f"### 判定対象のテキスト（これのみを判定する）\n{item['candidate_ja']}\n")


def verdict_of(parsed: dict | None) -> int | None:
    """Both prompts expose a Boolean SRR decision, under different field names."""
    if not isinstance(parsed, dict):
        return None
    if "events" in parsed:
        ev = parsed.get("events") or []
        return int(any(e.get("R1") and e.get("R2") and e.get("R3") for e in ev))
    for k in ("spontaneous_reframe", "SRR", "srr", "srr_label", "label"):
        if k in parsed:
            v = parsed[k]
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, (int, float)):
                return int(v > 0)
            if isinstance(v, str) and v.strip().lower() in ("true", "false", "0", "1"):
                return int(v.strip().lower() in ("true", "1"))
    return None


def score_one(key: str, which: str, lang: str, item: dict) -> dict:
    path = RAW / f"{which}_{lang}_{item['id']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    res = call_openai(key, prompt_text(which), user_message(item, lang), 1536)
    parsed = parse_json(res["content"] or "")
    rec = {"id": item["id"], "prompt": which, "lang": lang,
           "gold": int(item["PI_SRR_label"]), "verdict": verdict_of(parsed),
           "parsed": parsed, "error": res["error"]}
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def task_score():
    key = load_key()
    its = items()
    jobs = [(w, l, it) for w, l in CELLS for it in its]
    print(f"judgments to make: {len(jobs)} ({len(CELLS)} cells x {len(its)} items)")
    done = failed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rec in pool.map(lambda j: score_one(key, *j), jobs):
            done += 1
            if rec["verdict"] is None:
                failed += 1
            if done % 50 == 0:
                print(f"  {done}/{len(jobs)} ({failed} unparsed)")
    print(f"done: {done}, {failed} unparsed -> {RAW}")


def kappa(a: list[int], b: list[int]) -> dict:
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    tp = sum(1 for x, y in zip(a, b) if x and y)
    fn = sum(1 for x, y in zip(a, b) if x and not y)
    fp = sum(1 for x, y in zip(a, b) if not x and y)
    tn = sum(1 for x, y in zip(a, b) if not x and not y)
    return {"n": n, "kappa": (po - pe) / (1 - pe) if pe < 1 else float("nan"),
            "percent_agreement": po, "pabak": 2 * po - 1,
            "gold_positive_rate": pa, "judge_positive_rate": pb,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (fp + tn) if fp + tn else float("nan"),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def task_analyse():
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RAW.glob("*.json"))]
    by = {}
    for r in recs:
        if r["verdict"] is not None:
            by.setdefault((r["prompt"], r["lang"]), []).append(r)
    print(f"{'cell':12}{'n':>5}{'kappa':>9}{'agree':>8}{'sens':>7}{'spec':>7}"
          f"{'judge pos':>11}")
    report = {"model": MODEL, "cells": {}}
    for w, l in CELLS:
        rs = sorted(by.get((w, l), []), key=lambda r: r["id"])
        if not rs:
            print(f"{w}/{l:9}    -   (not scored)")
            continue
        k = kappa([r["gold"] for r in rs], [r["verdict"] for r in rs])
        tag = f"{w}/{l}"
        print(f"{tag:12}{k['n']:5}{k['kappa']:+9.3f}{k['percent_agreement']:8.3f}"
              f"{k['sensitivity']:7.3f}{k['specificity']:7.3f}"
              f"{k['judge_positive_rate']:11.3f}")
        report["cells"][tag] = k

    # agreement between the two prompts on the same items and language
    print()
    for l in ("en", "ja"):
        a5 = {r["id"]: r["verdict"] for r in by.get(("A5", l), [])}
        a8 = {r["id"]: r["verdict"] for r in by.get(("A8", l), [])}
        ids = sorted(set(a5) & set(a8))
        if ids:
            k = kappa([a5[i] for i in ids], [a8[i] for i in ids])
            print(f"A.5 vs A.8 on the same {l} items: n={k['n']} "
                  f"kappa={k['kappa']:+.3f} agreement={k['percent_agreement']:.3f}")
            report[f"a5_vs_a8_{l}"] = k
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["score", "analyse"], required=True)
    args = ap.parse_args()
    (task_score if args.task == "score" else task_analyse)()


if __name__ == "__main__":
    main()
