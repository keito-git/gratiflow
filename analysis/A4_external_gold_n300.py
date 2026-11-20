"""
A4_external_gold_n300.py
========================
JAIHC major revision — Reviewer 1, comments #5 and #9.

  #5 "... use a larger dataset to establish more convincing evidence concerning
      the reliability of the proposed measurement instrument."
  #9 "... SRR validation relies on a single English-language dataset."

The submitted manuscript reported instrument validation only on the N = 70
expert-annotated subset. A second, larger validation against an INDEPENDENT gold
standard — the reframing-strategy labels distributed with Ziems et al. (2022) —
had already been executed (2026-06-05) but was not reported. It is analysed here
and added to the revision, because it characterises the operating point of the
SRR classifier in a way the N = 70 study cannot.

Gold construction (as executed in python/srr_realdata_paired_validation.py):
  positive      : crowd-written reframes labelled growth / optimism /
                  self_affirmation / thankfulness (n = 150)
  hard negative : reframes labelled impermanence / neutralizing (n = 75)
                  — genuinely reframed text whose strategy is deliberately
                  OUTSIDE the SRR definition of same-event reappraisal
  easy negative : the unreframed original text (n = 75)

The two gold standards answer different questions and must not be conflated:
the N = 70 human gold asks "does SRR agree with an expert applying the SRR
rubric?"; the N = 300 dataset gold asks "does SRR fire on any text the dataset
calls a positive reframe?". SRR is deliberately narrower than the latter, so a
low sensitivity against it is an expected property of the construct, not a
malfunction. This script quantifies that gap rather than hiding it.

Outputs
-------
results/A4_external_gold.json
results/A4_external_gold.md

Author: Keito Inoshita
Date  : 2026-09-01
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
DATA = PROJECT / "data" / "processed"
PAIRED = DATA / "srr_realdata_paired_validation" / "srr_realdata_paired_results_300.csv"
SOLO = DATA / "srr_realdata_validation" / "srr_realdata_results_300.csv"
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20260901)
N_BOOT = 20000


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(centre - half), float(centre + half)


def kappa_and_ci(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)

    def k_of(a, b):
        po = (a == b).mean(axis=-1)
        pa, pb = (a == 1).mean(axis=-1), (b == 1).mean(axis=-1)
        pe = pa * pb + (1 - pa) * (1 - pb)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (po - pe) / (1 - pe)

    point = float(k_of(y_true, y_pred))
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    kb = k_of(y_true[idx], y_pred[idx])
    kb = kb[np.isfinite(kb)]
    return point, [float(np.percentile(kb, 2.5)), float(np.percentile(kb, 97.5))]


def load(path: Path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": r["item_id"],
                "gold": 1 if r["gold_label"].strip().lower() == "true" else 0,
                "pred": 1 if r["predicted_label"].strip().lower() == "true" else 0,
                "sample_type": r["sample_type"],
                "strategy": r["strategy"],
            })
    return rows


def metrics(rows, label: str):
    g = np.array([r["gold"] for r in rows])
    p = np.array([r["pred"] for r in rows])
    n = len(rows)
    tp = int(((g == 1) & (p == 1)).sum())
    fp = int(((g == 0) & (p == 1)).sum())
    fn = int(((g == 1) & (p == 0)).sum())
    tn = int(((g == 0) & (p == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    acc = (tp + tn) / n
    bal = (sens + spec) / 2
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan")
    kappa, kci = kappa_and_ci(g, p)

    # Youden's J and its bootstrap CI: a prevalence-free summary of the operating point.
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    gb, pb = g[idx], p[idx]
    tpb = ((gb == 1) & (pb == 1)).sum(axis=1)
    fnb = ((gb == 1) & (pb == 0)).sum(axis=1)
    tnb = ((gb == 0) & (pb == 0)).sum(axis=1)
    fpb = ((gb == 0) & (pb == 1)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        jb = tpb / (tpb + fnb) + tnb / (tnb + fpb) - 1
    jb = jb[np.isfinite(jb)]

    return {
        "label": label, "n": n,
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "accuracy": acc, "accuracy_ci95": list(wilson_ci(tp + tn, n)),
        "sensitivity_recall": sens, "sensitivity_ci95": list(wilson_ci(tp, tp + fn)),
        "specificity": spec, "specificity_ci95": list(wilson_ci(tn, tn + fp)),
        "precision": prec, "precision_ci95": list(wilson_ci(tp, tp + fp)),
        "f1": f1, "balanced_accuracy": bal,
        "youden_j": float(sens + spec - 1),
        "youden_j_ci95": [float(np.percentile(jb, 2.5)), float(np.percentile(jb, 97.5))],
        "cohens_kappa": kappa, "kappa_ci95": kci,
        "gold_positive_rate": float(g.mean()), "pred_positive_rate": float(p.mean()),
    }


def by_group(rows, key: str):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = {}
    for name, sub in sorted(groups.items()):
        g = np.array([r["gold"] for r in sub])
        p = np.array([r["pred"] for r in sub])
        n = len(sub)
        fire = int(p.sum())
        out[name] = {
            "n": n,
            "gold_positive": int(g.sum()),
            "srr_fired": fire,
            "srr_fire_rate": float(p.mean()),
            "srr_fire_rate_ci95": list(wilson_ci(fire, n)),
            "accuracy": float((g == p).mean()),
        }
    return out


def write_markdown(res, path: Path):
    L = []
    A = L.append
    A("# A4 — Second instrument validation against an independent gold standard (N = 300)\n")
    A("Reviewer 1, comments #5 (larger validation set) and #9 (external validity).\n")
    A("Gold labels come from the reframing-strategy annotations distributed with "
      "Ziems et al. (2022), not from the author. They are therefore independent of "
      "both the SRR rubric and the expert annotator used for the N = 70 study.\n")
    A("**These two validations answer different questions.** The N = 70 study asks "
      "whether an LLM applying the SRR rubric agrees with a human applying the same "
      "rubric. The N = 300 study asks whether SRR fires on every text the source "
      "dataset calls a positive reframe. SRR is by construction narrower than the "
      "dataset's notion of a reframe — it requires reappraisal of the SAME negative "
      "event and excludes separate-event positivity (X2) and pure future planning "
      "(X1) — so a low sensitivity against this gold is an expected consequence of "
      "the operational definition, and the number is reported here for exactly that "
      "reason.\n")

    for key in ("paired", "solo"):
        m = res[key]["overall"]
        A(f"\n## {'Paired (context-aware) evaluation' if key == 'paired' else 'Solo evaluation (reframed text only)'}\n")
        A(f"- N = {m['n']}; gold positive rate {m['gold_positive_rate']:.3f}; "
          f"SRR positive rate {m['pred_positive_rate']:.3f}")
        A(f"- Accuracy {m['accuracy']:.3f} [{m['accuracy_ci95'][0]:.3f}, {m['accuracy_ci95'][1]:.3f}]")
        A(f"- **Specificity {m['specificity']:.3f}** "
          f"[{m['specificity_ci95'][0]:.3f}, {m['specificity_ci95'][1]:.3f}]")
        A(f"- **Sensitivity {m['sensitivity_recall']:.3f}** "
          f"[{m['sensitivity_ci95'][0]:.3f}, {m['sensitivity_ci95'][1]:.3f}]")
        A(f"- Precision {m['precision']:.3f} "
          f"[{m['precision_ci95'][0]:.3f}, {m['precision_ci95'][1]:.3f}]")
        A(f"- Balanced accuracy {m['balanced_accuracy']:.3f}; "
          f"Youden's J {m['youden_j']:.3f} "
          f"[{m['youden_j_ci95'][0]:.3f}, {m['youden_j_ci95'][1]:.3f}]")
        A(f"- Cohen's kappa {m['cohens_kappa']:.3f} "
          f"[{m['kappa_ci95'][0]:.3f}, {m['kappa_ci95'][1]:.3f}]")
        A(f"- Confusion: TP {m['confusion']['TP']}, FP {m['confusion']['FP']}, "
          f"FN {m['confusion']['FN']}, TN {m['confusion']['TN']}")

    A("\n## Firing rate by sample type (paired evaluation)\n")
    A("| Sample type | n | SRR fires | Rate | 95% CI |")
    A("|---|---|---|---|---|")
    for name, g in res["paired"]["by_sample_type"].items():
        A(f"| {name} | {g['n']} | {g['srr_fired']} | {g['srr_fire_rate']:.3f} | "
          f"[{g['srr_fire_rate_ci95'][0]:.3f}, {g['srr_fire_rate_ci95'][1]:.3f}] |")

    A("\n## Firing rate by annotated reframing strategy (paired evaluation)\n")
    A("| Strategy | n | Gold positive | SRR fires | Rate | 95% CI |")
    A("|---|---|---|---|---|---|")
    for name, g in res["paired"]["by_strategy"].items():
        A(f"| {name} | {g['n']} | {g['gold_positive']} | {g['srr_fired']} | "
          f"{g['srr_fire_rate']:.3f} | [{g['srr_fire_rate_ci95'][0]:.3f}, "
          f"{g['srr_fire_rate_ci95'][1]:.3f}] |")

    A("\n## Reading of the two validations together\n")
    p = res["paired"]["overall"]
    A(f"- Against the dataset gold, SRR is a **high-specificity, low-sensitivity** "
      f"instrument: specificity {p['specificity']:.3f}, sensitivity "
      f"{p['sensitivity_recall']:.3f}. It almost never labels an unreframed or "
      f"out-of-scope text as spontaneous reframing, but it declines a large share of "
      f"texts the dataset counts as reframes.")
    A("- The error is therefore directional. In deployment SRR **under-counts** "
      "autonomous production; it does not inflate it. A fading controller driven by "
      "SRR consequently fades support later than a perfectly sensitive instrument "
      "would, which is the conservative direction for a well-being application.")
    A("- The direction of the bias also matters for the between-condition contrast: "
      "an instrument that under-counts positives in both arms cannot manufacture an "
      "A > B difference, though it does attenuate whatever difference exists.")
    A(f"- Sensitivity is strategy-dependent. Comparing the per-strategy firing rates "
      f"above shows where the SRR definition and the dataset's definition part "
      f"company, and this is the concrete evidence base for the rubric refinements "
      f"discussed in the revised Section 7.")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    res = {"generated_at": "2026-09-01",
           "purpose": "JAIHC major revision, Reviewer 1 comments #5 and #9",
           "source_files": {"paired": str(PAIRED.relative_to(PROJECT)),
                            "solo": str(SOLO.relative_to(PROJECT))}}
    for key, path in (("paired", PAIRED), ("solo", SOLO)):
        rows = load(path)
        res[key] = {"overall": metrics(rows, key),
                    "by_sample_type": by_group(rows, "sample_type"),
                    "by_strategy": by_group(rows, "strategy")}
    (OUT / "A4_external_gold.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(res, OUT / "A4_external_gold.md")
    print((OUT / "A4_external_gold.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
