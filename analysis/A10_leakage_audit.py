"""
A10_leakage_audit.py
====================
Audits label leakage between the frozen judge prompt and the N = 70 instrument-
validation set, and recomputes agreement with the leaked items removed.

Why this exists
---------------
Reviewer 3 (round 2, major 4b) observes that worked examples carrying their own
labels inside the judge prompt of Appendix A.8 also appear as items of the
validation set. An item the judge was shown together with its answer cannot
contribute independent evidence of agreement, so any such item inflates the
reported kappa. The manuscript discloses two such coincidences (R2(a) and R2(b));
this script determines the full set by matching the prompt's example texts
against the stored validation items, then recomputes the agreement statistics on
the remaining items.

Matching is done on a normalised form of the candidate text, because the prompt
quotes the corpus item with its own line breaks and quotation marks.

Usage
-----
  python3 A10_leakage_audit.py

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
VAL = PROJECT / "data" / "processed" / "srr_human_validation"
TEX = HERE.parent / "03_manuscript" / "main_jaihc.tex"


def norm(s: str) -> str:
    """Normalise for matching: fold quotes and whitespace, drop case."""
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"[^a-z0-9' ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def block(label: str) -> str:
    """The verbatim prompt block carrying `label` in Appendix A."""
    tex = TEX.read_text(encoding="utf-8")
    m = re.search(r"\\begin\{Verbatim\}\[[^\]]*label=" + re.escape(label)
                  + r"\]\n(.*?)\\end\{Verbatim\}", tex, re.S)
    if not m:
        raise SystemExit(f"verbatim block label={label} not found in {TEX}")
    return m.group(1)


def quoted_strings(blk: str) -> list[str]:
    """Every double-quoted span in a prompt block, with wrapped lines joined."""
    flat = re.sub(r"\s+", " ", blk)
    return [s.strip() for s in re.findall(r'"([^"]{15,400})"', flat)]


def validation_items() -> list[dict]:
    f = VAL / "annotation_sheet_filled_r2_clarified.csv"
    with f.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main():
    items = validation_items()
    print(f"validation items: {len(items)}\n")

    for label, name in (("llm-judge", "Appendix A.8 (instrument-validation judge)"),
                        ("affect", "Appendix A.5 (deployed Affect-Analysis judge)")):
        blk = block(label)
        nb = norm(blk)
        quotes = quoted_strings(blk)
        print(f"== {name} ==")
        print(f"   block: {len(blk.splitlines())} lines, {len(quotes)} quoted spans")
        hits = []
        for r in items:
            cand = norm(r["candidate_text"])
            if len(cand) < 25:
                continue
            # an item is leaked if its candidate text appears in the prompt, or if
            # the prompt quotes a long prefix of it
            probe = " ".join(cand.split()[:8])
            if cand in nb or (len(probe) > 30 and probe in nb):
                hits.append(r)
        print(f"   validation items appearing in this prompt: {len(hits)}")
        for r in hits:
            print(f"     {r['id']}  gold={r['PI_SRR_label']}  "
                  f"{r['candidate_text'][:72]}")
        if hits:
            print("   ids to exclude: " + ", ".join(r["id"] for r in hits))
        print()
    recompute_without_leakage()



# ── Recomputation with the leaked items excluded ─────────────────────────────

LEAKED = ["H07", "H09", "H11", "H45", "H46", "H53", "H63"]


def _kappa(a: list[int], b: list[int]) -> dict:
    n = len(a)
    both1 = sum(1 for x, y in zip(a, b) if x and y)
    both0 = sum(1 for x, y in zip(a, b) if not x and not y)
    d01 = sum(1 for x, y in zip(a, b) if not x and y)
    d10 = sum(1 for x, y in zip(a, b) if x and not y)
    po = (both1 + both0) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {"n": n, "kappa": k, "percent_agreement": po,
            "pabak": 2 * po - 1, "positive_rate_a": pa, "positive_rate_b": pb,
            "discordant_0to1": d01, "discordant_1to0": d10}


def recompute_without_leakage():
    import csv as _csv
    items = {r["id"]: r for r in validation_items()}
    llm = {r["id"]: int(r["llm_srr_label"])
           for r in _csv.DictReader((VAL / "llm_labels_r2_clarified.csv")
                                    .open(encoding="utf-8-sig"))}
    key = json.loads((HERE / "results" / "A5_blind_id_key.json").read_text(encoding="utf-8"))
    a2_path = HERE.parent / "06_annotator2_package" / "annotator2_labels.csv"
    a2 = {}
    with a2_path.open(encoding="utf-8-sig") as fh:
        for r in _csv.DictReader(fh):
            hid = key.get(r["blind_id"])
            if hid:
                a2[hid] = int(r["SRR_label"])

    print("== Agreement with and without the leaked items ==")
    print(f"   leaked items excluded: {', '.join(LEAKED)}")
    pairs = {
        "annotator 1 vs annotator 2": lambda i: (int(items[i]["PI_SRR_label"]), a2.get(i)),
        "annotator 1 vs LLM":         lambda i: (int(items[i]["PI_SRR_label"]), llm.get(i)),
        "annotator 2 vs LLM":         lambda i: (a2.get(i), llm.get(i)),
    }
    for name, get in pairs.items():
        for tag, ids in (("all   ", list(items)),
                         ("no-leak", [i for i in items if i not in LEAKED])):
            xs = [get(i) for i in ids]
            xs = [(x, y) for x, y in xs if x is not None and y is not None]
            r = _kappa([x for x, _ in xs], [y for _, y in xs])
            print(f"   {name:28} {tag}  n={r['n']:3}  kappa={r['kappa']:+.3f}  "
                  f"agree={r['percent_agreement']:.3f}  PABAK={r['pabak']:+.3f}  "
                  f"pos={r['positive_rate_a']:.3f}/{r['positive_rate_b']:.3f}")
        print()

if __name__ == "__main__":
    main()
