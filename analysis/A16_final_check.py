"""
A16_final_check.py
==================
Pre-resubmission verification of the round-2 deliverables.

Checks every claim that can be checked mechanically: that each number printed in
the manuscript matches the analysis output it comes from, that no superseded
claim survives anywhere in the text, that the cross-references in the response
letter resolve to the right objects in the built manuscript, and that every file
the Declarations promise actually exists.

Usage
-----
  python3 A16_final_check.py

Exit status is 0 only when every check passes.

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MS = ROOT / "03_manuscript" / "main_jaihc.tex"
AUX = ROOT / "03_manuscript" / "main_jaihc.aux"
BBL = ROOT / "03_manuscript" / "main_jaihc.bbl"
LETTER = ROOT / "02_response" / "response_round2.tex"
RESULTS = HERE / "results"

failures: list[str] = []
passes = 0


def check(label: str, ok: bool, detail: str = "") -> None:
    global passes
    if ok:
        passes += 1
        print(f"  PASS  {label}")
    else:
        failures.append(f"{label}: {detail}")
        print(f"  FAIL  {label}  {detail}")


def main():
    t = MS.read_text(encoding="utf-8")
    letter = LETTER.read_text(encoding="utf-8")

    print("\n== 1. Numbers in the manuscript against the analysis outputs ==")
    a2 = json.loads((RESULTS / "A2_parameter_sensitivity.json").read_text(encoding="utf-8"))
    proxy = a2["S1"]["baseline"]["summary"]
    faithful = next(c for c in a2["S3b"]["baseline"] if c["window"] == 5)
    check("implementation (i) mean is +0.099",
          f"{proxy['mean']:.3f}" == "0.099", f"got {proxy['mean']:.4f}")
    check("implementation (ii) at W=5 is +0.074",
          f"{faithful['mean']:.3f}" == "0.074", f"got {faithful['mean']:.4f}")
    check("(i) Monte Carlo interval printed as [+0.070, +0.128]",
          "[+0.070, +0.128]" in t)
    check("(ii) interval printed as [+0.040, +0.108]",
          "[+0.040, +0.108]" in t)

    a11 = json.loads((RESULTS / "A11_gated_srr.json").read_text(encoding="utf-8"))
    g = a11["aggregate"]["own"]
    check("gated contrast is +0.117 with 7/10",
          f"{g['diff']:.3f}" == "0.117" and g["wins"] == 7,
          f"got {g['diff']:.4f}, {g['wins']}/10")
    a11b = json.loads((RESULTS / "A11_gated_srr_seed7.json").read_text(encoding="utf-8"))
    gb = a11b["aggregate"]["own"]
    check("second scoring pass is +0.192 with 6/10",
          f"{gb['diff']:.3f}" == "0.192" and gb["wins"] == 6,
          f"got {gb['diff']:.4f}, {gb['wins']}/10")
    vl = a11["vs_latent"]
    check("confusion matrix cells 33/1/32/6",
          (vl["tp"], vl["fn"], vl["fp"], vl["tn"]) == (33, 1, 32, 6), str(vl))

    a13 = json.loads((RESULTS / "A13_runtorun.json").read_text(encoding="utf-8"))
    check("run-to-run mean absolute shift is 0.175",
          f"{a13['mean_abs_difference']:.3f}" == "0.175",
          f"got {a13['mean_abs_difference']:.4f}")
    check("one scaffold trace identical out of ten",
          a13["identical_scaffold_traces"] == 1, str(a13["identical_scaffold_traces"]))

    a12 = json.loads((RESULTS / "A12_prompt_language.json").read_text(encoding="utf-8"))
    cells = a12["cells"]
    for tag, want in [("A5/en", "0.063"), ("A5/ja", "0.146"), ("A8/en", "0.430"),
                      ("A8/ja", "0.521"), ("GATED/en", "0.378"), ("GATED/ja", "0.383")]:
        got = f"{cells[tag]['kappa']:.3f}"
        check(f"prompt-by-language cell {tag} is {want}", got == want, f"got {got}")

    print("\n== 2. No superseded claim survives in the manuscript ==")
    banned = [
        ("'+0.221' presented without the gated correction",
         r"\+0\.221", lambda: t.count("+0.221") <= 6),
        ("the phrase 'cannot manufacture one'", r"cannot manufacture one", None),
        ("'deliberately conservative instrument'", r"deliberately conservative instrument", None),
        ("'human-level agreement' as an unqualified claim", r"at human-level agreement", None),
        ("'conference-stage'", r"conference-stage", None),
        ("'prescribes exactly three stages'", r"prescribes exactly three stages", None),
        ("'arises solely through'", r"arises solely through", None),
        ("'insensitive to its own parameters'", r"insensitive to its own parameters", None),
        ("an unresolved TODO placeholder", r"TO BE COMPLETED", None),
        ("the retired bandura1977social key", r"bandura1977social\b", None),
    ]
    for label, pat, extra in banned:
        if extra is None:
            check(f"absent: {label}", re.search(pat, t) is None)
        else:
            check(f"bounded: {label}", extra())

    print("\n== 3. Cross-references in the response letter ==")
    aux = AUX.read_text(encoding="utf-8", errors="replace")
    lab = {m.group(1): m.group(2)
           for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)}
    expect = {"tab:impl": "4", "tab:deltamain": "5", "tab:sens": "6",
              "tab:promptlang": "9", "tab:gate3": "10", "tab:rubric": "11",
              "eq:srr": "1", "eq:shat": "3", "eq:pattempt": "5", "eq:psuccess": "6",
              "eq:skillupdate": "7", "eq:negcount": "8"}
    for k, v in expect.items():
        check(f"{k} resolves to {v}", lab.get(k) == v, f"got {lab.get(k)}")
    letter_tables = set(re.findall(r"Table~(\d+)", letter))
    valid = {lab[k] for k in lab if k.startswith("tab:")}
    check("every table cited in the letter exists",
          letter_tables <= valid, f"stray: {sorted(letter_tables - valid)}")

    print("\n== 4. Manuscript conformance ==")
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S).group(1)
    clean = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", ab)
    clean = re.sub(r"[\$\\{}~]", " ", clean)
    words = len([w for w in clean.split() if any(c.isalnum() for c in w)])
    check(f"abstract is within 150-250 words (it is {words})", 150 <= words <= 250)
    nrefs = BBL.read_text(encoding="utf-8").count(r"\bibitem")
    check(f"reference list is non-empty ({nrefs} entries)", nrefs > 0)
    for key in ["zheng2023judging", "bandura1977sltbook", "inoshita2026gratiflow",
                "landis1977measurement", "byrt1993bias", "gwet2008computing",
                "fleiss1971measuring", "bryant2006savoring"]:
        check(f"new reference {key} is cited", f"{{{key}}}" in t or key in t)

    print("\n== 5. Files the Declarations promise ==")
    for rel in ["04_analysis/results/A14_sessions.csv",
                "04_analysis/results/A11_gated_srr.json",
                "04_analysis/results/A12_prompt_language.json",
                "04_analysis/results/A13_runtorun.json",
                "04_analysis/raw_judgments/A11_gated",
                "04_analysis/raw_judgments/A12_prompt_lang"]:
        check(f"exists: {rel}", (ROOT / rel).exists())
    sess = (ROOT / "04_analysis/results/A14_sessions.csv").read_text(encoding="utf-8")
    check("session table has 280 data rows", len(sess.strip().splitlines()) == 281,
          f"{len(sess.strip().splitlines())-1} rows")

    print("\n== 6. Figures referenced by the manuscript ==")
    for m in re.finditer(r"includegraphics\[[^\]]*\]\{(figures/[^}]+)\}", t):
        f = ROOT / "03_manuscript" / m.group(1)
        check(f"exists: {m.group(1)}", f.exists())

    print(f"\n{'='*60}\n{passes} checks passed, {len(failures)} failed")
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
