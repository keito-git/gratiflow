"""
A1_statistics_reanalysis.py
===========================
JAIHC major revision — Reviewer 1, comments #6 and #8.

  #8 "Improve Statistical Reporting: report uncertainty measures alongside
      means and SDs. Confidence intervals for principal outcomes, SRR
      classification metrics, and between-condition differences ...
      effect sizes and robustness analyses."
  #6 "Interpret Cohen's Kappa More Carefully."

This script adds inferential uncertainty to results that were previously
reported as point estimates only. It RE-ANALYSES existing frozen data; it does
not re-run any simulation or any LLM call, so every number here is traceable to
the files already deposited under data/processed/.

Outputs
-------
results/A1_statistics.json      machine-readable results
results/A1_statistics.md        human-readable summary (for the response letter)

Author: Keito Inoshita
Date  : 2026-09-01
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

# ── Paths ────────────────────────────────────────────────────────────────────

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]                       # ポジティブ思考への行動変容/
DATA = PROJECT / "data" / "processed"
SESSIONS = DATA / "ext_study1_fixed" / "results"
SENS = DATA / "ext_sensitivity"
HUMAN_VAL = DATA / "srr_human_validation"
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

PERSONA_IDS = [f"P{i}" for i in range(1, 11)]
PERSONA_LABELS = {
    "P1": "Novice, steady growth",
    "P2": "Novice, stagnant",
    "P3": "Intermediate, stable growth",
    "P4": "Novice, high-responsive",
    "P5": "Intermediate, cautious",
    "P6": "Advanced, high-autonomous",
    "P7": "Novice, high-negativity",
    "P8": "Intermediate, fluctuating",
    "P9": "Novice, passive-observer",
    "P10": "Intermediate, rapid-growth",
}

RNG = np.random.default_rng(20260901)
N_BOOT = 20000


# ── Generic inference helpers ────────────────────────────────────────────────

def bootstrap_ci(values, statistic=np.mean, n_boot: int = N_BOOT, alpha: float = 0.05):
    """Percentile bootstrap CI for a one-sample statistic."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    idx = RNG.integers(0, n, size=(n_boot, n))
    boots = statistic(values[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), boots


def t_ci(values, alpha: float = 0.05):
    """Student-t CI for the mean (reported alongside the bootstrap CI)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = v.mean()
    se = v.std(ddof=1) / math.sqrt(n)
    crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return float(m - crit * se), float(m + crit * se)


def cohens_dz(values):
    """Paired-samples effect size d_z = mean(diff) / sd(diff)."""
    v = np.asarray(values, dtype=float)
    sd = v.std(ddof=1)
    return float(v.mean() / sd) if sd > 0 else float("nan")


def dz_ci(values, alpha: float = 0.05):
    lo, hi, _ = bootstrap_ci(values, statistic=lambda a, axis: a.mean(axis=axis)
                             / np.maximum(a.std(axis=axis, ddof=1), 1e-12), alpha=alpha)
    return lo, hi


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(centre - half), float(centre + half)


def sign_test(values):
    """Exact two-sided sign test against a median of zero (zeros dropped)."""
    v = np.asarray(values, dtype=float)
    nz = v[v != 0]
    k = int((nz > 0).sum())
    n = int(len(nz))
    if n == 0:
        return {"n_nonzero": 0, "n_positive": 0, "p_value": float("nan")}
    p = float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    return {"n_nonzero": n, "n_positive": k, "p_value": p}


# ── Cohen's kappa with uncertainty ───────────────────────────────────────────

def kappa_from_counts(tp: int, fp: int, fn: int, tn: int):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((fp + tn) / n) * ((fn + tn) / n)
    pe = p_yes + p_no
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return kappa, po, pe


def kappa_se_fleiss(tp: int, fp: int, fn: int, tn: int):
    """
    Asymptotic SE of Cohen's kappa (Fleiss, Cohen & Everitt 1969) for the 2x2 case.
    Reported so that readers can reproduce the CI without the bootstrap.
    """
    n = tp + fp + fn + tn
    p = np.array([[tp, fp], [fn, tn]], dtype=float) / n   # rows: rater A (human)
    pi_ = p.sum(axis=1)      # human marginals
    p_j = p.sum(axis=0)      # LLM marginals
    po = np.trace(p)
    pe = float((pi_ * p_j).sum())
    if pe >= 1:
        return float("nan")
    k = (po - pe) / (1 - pe)

    term1 = 0.0
    for i in range(2):
        term1 += p[i, i] * (1 - (pi_[i] + p_j[i]) * (1 - k)) ** 2
    term2 = 0.0
    for i in range(2):
        for j in range(2):
            if i != j:
                term2 += p[i, j] * (p_j[i] + pi_[j]) ** 2
    term2 *= (1 - k) ** 2
    term3 = (k - pe * (1 - k)) ** 2
    var = (term1 + term2 - term3) / (n * (1 - pe) ** 2)
    return float(math.sqrt(var)) if var > 0 else float("nan")


def kappa_bootstrap_ci(y_human, y_llm, n_boot: int = N_BOOT, alpha: float = 0.05):
    """Item-level (case-resampling) bootstrap CI for kappa."""
    y_human = np.asarray(y_human, dtype=int)
    y_llm = np.asarray(y_llm, dtype=int)
    n = len(y_human)
    idx = RNG.integers(0, n, size=(n_boot, n))
    h = y_human[idx]
    l = y_llm[idx]
    tp = ((h == 1) & (l == 1)).sum(axis=1)
    fp = ((h == 0) & (l == 1)).sum(axis=1)
    fn = ((h == 1) & (l == 0)).sum(axis=1)
    tn = ((h == 0) & (l == 0)).sum(axis=1)
    po = (tp + tn) / n
    pe = ((tp + fn) / n) * ((tp + fp) / n) + ((fp + tn) / n) * ((fn + tn) / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        kb = (po - pe) / (1 - pe)
    kb = kb[np.isfinite(kb)]
    lo, hi = np.percentile(kb, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), kb


# ── Data loading ─────────────────────────────────────────────────────────────

def load_session_srr(pid: str, condition: str):
    """Session-level SRR from the frozen LLM-judged session records (seed 42)."""
    path = SESSIONS / f"condition_{condition}" / f"{pid}_sessions.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in records:
        neg = r.get("neg_count_reframe") or 0
        out[r["session"]] = (r["reframe_count"] / neg) if neg > 0 else None
    return out


def delta_srr(series: dict):
    early = [v for t, v in series.items() if 1 <= t <= 7 and v is not None]
    late = [v for t, v in series.items() if 8 <= t <= 14 and v is not None]
    if not early or not late:
        return None
    return sum(late) / len(late) - sum(early) / len(early)


def load_human_validation():
    """Human (expert) labels and blind LLM labels for the N=70 instrument test."""
    import csv
    human = {}
    with open(HUMAN_VAL / "annotation_sheet_filled_r2_clarified.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            human[row["id"].strip()] = int(row["PI_SRR_label"])
    llm = {}
    with open(HUMAN_VAL / "llm_labels_r2_clarified.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = [k for k in row if k.lower().strip().endswith("id")][0]
            lab = [k for k in row if "label" in k.lower()][0]
            llm[row[key].strip()] = int(row[lab])
    ids = sorted(set(human) & set(llm))
    return ids, np.array([human[i] for i in ids]), np.array([llm[i] for i in ids])


# ── Analyses ─────────────────────────────────────────────────────────────────

def analyse_persona_level():
    """Primary LLM-based outcome: per-persona A-B under EXPERIMENT_SEED = 42."""
    rows = []
    for pid in PERSONA_IDS:
        a = delta_srr(load_session_srr(pid, "adaptive-fading"))
        b = delta_srr(load_session_srr(pid, "fixed-high"))
        rows.append({"pid": pid, "label": PERSONA_LABELS[pid],
                     "delta_a": a, "delta_b": b, "diff": a - b})
    diffs = np.array([r["diff"] for r in rows])

    boot_lo, boot_hi, _ = bootstrap_ci(diffs)
    tlo, thi = t_ci(diffs)
    dz = cohens_dz(diffs)
    dz_lo, dz_hi = dz_ci(diffs)
    w = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox",
                       method="exact" if len(diffs) <= 25 else "auto")
    tt = stats.ttest_1samp(diffs, 0.0)

    return {
        "description": ("Per-persona A-B in Delta-SRR from the LLM-judged simulation "
                        "(EXPERIMENT_SEED = 42; N = 10 paired personas). "
                        "This is the quantity tabulated in Table 3 of the submitted manuscript."),
        "per_persona": rows,
        "n": int(len(diffs)),
        "mean": float(diffs.mean()),
        "sd_sample": float(diffs.std(ddof=1)),
        "median": float(np.median(diffs)),
        "ci95_bootstrap": [boot_lo, boot_hi],
        "ci95_t": [tlo, thi],
        "cohens_dz": dz,
        "cohens_dz_ci95_bootstrap": [dz_lo, dz_hi],
        "wilcoxon_signed_rank": {"statistic": float(w.statistic), "p_value": float(w.pvalue)},
        "one_sample_t": {"t": float(tt.statistic), "df": int(len(diffs) - 1),
                         "p_value": float(tt.pvalue)},
        "sign_test": sign_test(diffs),
        "n_personas_A_gt_B": int((diffs > 0).sum()),
    }


def analyse_seed_level():
    """Secondary outcome: 20-seed paired-RNG ensemble (ground-truth proxy SRR)."""
    import csv
    vals = []
    with open(SENS / "ext_sensitivity_multiseed_baseline.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vals.append(float(row["mean_advantage_A_over_B"]))
    v = np.array(vals)

    boot_lo, boot_hi, _ = bootstrap_ci(v)
    tlo, thi = t_ci(v)
    w = stats.wilcoxon(v, alternative="two-sided", zero_method="wilcox", method="exact")
    tt = stats.ttest_1samp(v, 0.0)
    return {
        "description": ("Seed-level mean A-B under the baseline multiplier regime, "
                        "paired-RNG design, 20 independent RNG seeds "
                        "(ground-truth proxy SRR, no LLM judgment). "
                        "This is the primary quantitative result of the manuscript."),
        "n_seeds": int(len(v)),
        "mean": float(v.mean()),
        "sd_sample": float(v.std(ddof=1)),
        "sd_population": float(v.std(ddof=0)),
        "median": float(np.median(v)),
        "ci95_bootstrap": [boot_lo, boot_hi],
        "ci95_t": [tlo, thi],
        "coefficient_of_variation": float(v.std(ddof=1) / v.mean()),
        "cohens_dz": cohens_dz(v),
        "cohens_dz_ci95_bootstrap": list(dz_ci(v)),
        "wilcoxon_signed_rank": {"statistic": float(w.statistic), "p_value": float(w.pvalue)},
        "one_sample_t": {"t": float(tt.statistic), "df": int(len(v) - 1),
                         "p_value": float(tt.pvalue)},
        "sign_test": sign_test(v),
        "n_seeds_A_gt_B": int((v > 0).sum()),
        "per_seed": vals,
    }


def analyse_instrument():
    """SRR instrument validation on Ziems et al. (2022), N = 70."""
    ids, h, l = load_human_validation()
    n = len(ids)
    tp = int(((h == 1) & (l == 1)).sum())
    fp = int(((h == 0) & (l == 1)).sum())
    fn = int(((h == 1) & (l == 0)).sum())
    tn = int(((h == 0) & (l == 0)).sum())

    kappa, po, pe = kappa_from_counts(tp, fp, fn, tn)
    se = kappa_se_fleiss(tp, fp, fn, tn)
    klo, khi, _ = kappa_bootstrap_ci(h, l)
    z = stats.norm.ppf(0.975)

    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")

    # F1 has no closed-form interval: bootstrap it on the same item resamples.
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    hb, lb = h[idx], l[idx]
    tpb = ((hb == 1) & (lb == 1)).sum(axis=1)
    fpb = ((hb == 0) & (lb == 1)).sum(axis=1)
    fnb = ((hb == 1) & (lb == 0)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1b = 2 * tpb / (2 * tpb + fpb + fnb)
    f1b = f1b[np.isfinite(f1b)]
    f1_lo, f1_hi = np.percentile(f1b, [2.5, 97.5])

    # Prevalence- and bias-adjusted kappa: diagnoses WHY kappa is only moderate.
    pabak = 2 * po - 1
    prevalence_index = abs(tp - tn) / n
    bias_index = abs(fp - fn) / n

    mcnemar_p = float(stats.binomtest(fp, fp + fn, 0.5, alternative="two-sided").pvalue) \
        if (fp + fn) > 0 else float("nan")

    return {
        "description": ("Human (single expert) vs. blind LLM judgment on N = 70 items "
                        "from Ziems et al. (2022), rubric r2_clarified."),
        "n": n,
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "cohens_kappa": float(kappa),
        "kappa_se_fleiss1969": se,
        "kappa_ci95_analytic": [float(kappa - z * se), float(kappa + z * se)],
        "kappa_ci95_bootstrap": [klo, khi],
        "observed_agreement_po": float(po),
        "expected_agreement_pe": float(pe),
        "pabak": float(pabak),
        "prevalence_index": float(prevalence_index),
        "bias_index": float(bias_index),
        "accuracy": float(acc), "accuracy_ci95_wilson": list(wilson_ci(tp + tn, n)),
        "precision": float(prec), "precision_ci95_wilson": list(wilson_ci(tp, tp + fp)),
        "recall": float(rec), "recall_ci95_wilson": list(wilson_ci(tp, tp + fn)),
        "f1": float(f1), "f1_ci95_bootstrap": [float(f1_lo), float(f1_hi)],
        "mcnemar_exact_p": mcnemar_p,
        "human_positive_rate": float(h.mean()),
        "llm_positive_rate": float(l.mean()),
        "note": ("The analytic and bootstrap intervals are reported together because the "
                 "asymptotic SE is unreliable at N = 70 with a positive rate near 0.3."),
    }


def analyse_regimes():
    """Per-regime uncertainty for the four multiplier regimes (single-seed, 10 personas)."""
    full = json.loads((SENS / "ext_sensitivity_full_results.json").read_text(encoding="utf-8"))
    paired = full["paired_rng_regime_sensitivity"] if "paired_rng_regime_sensitivity" in full \
        else full.get("regime_sensitivity_paired_rng", {})
    out = {}
    for regime, res in paired.items():
        diffs = np.array([v["advantage_A_over_B"] for v in res["per_persona"].values()
                          if v["advantage_A_over_B"] is not None], dtype=float)
        if len(diffs) == 0:
            continue
        if np.allclose(diffs, 0.0):
            entry = {"n_personas": int(len(diffs)), "mean": 0.0, "sd_sample": 0.0,
                     "ci95_bootstrap": [0.0, 0.0], "ci95_t": [0.0, 0.0],
                     "cohens_dz": None, "wilcoxon_p": None,
                     "note": "Degenerate by construction: all differences are exactly zero."}
        else:
            lo, hi, _ = bootstrap_ci(diffs)
            tlo, thi = t_ci(diffs)
            w = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox",
                               method="exact")
            entry = {"n_personas": int(len(diffs)), "mean": float(diffs.mean()),
                     "sd_sample": float(diffs.std(ddof=1)),
                     "ci95_bootstrap": [lo, hi], "ci95_t": [tlo, thi],
                     "cohens_dz": cohens_dz(diffs), "wilcoxon_p": float(w.pvalue)}
        entry["multipliers"] = res["multipliers"]
        entry["n_personas_A_gt_B"] = int((diffs > 0).sum())
        out[regime] = entry
    return out


# ── Report ───────────────────────────────────────────────────────────────────

def fmt_ci(ci, digits=3):
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def write_markdown(res: dict, path: Path):
    p = res["persona_level"]
    s = res["seed_level"]
    i = res["instrument"]
    lines = []
    A = lines.append
    A("# A1 — Statistical re-analysis with uncertainty measures\n")
    A("Reviewer 1, comments #6 (kappa interpretation) and #8 (statistical reporting).\n")
    A("All numbers are re-derived from the frozen data already deposited in "
      "`data/processed/`; no simulation and no LLM call was re-executed.\n")

    A("\n## 1. Primary outcome — seed-level A-B (20 paired RNG seeds, baseline regime)\n")
    A(f"- Mean A-B = **{s['mean']:+.4f}** (sample SD {s['sd_sample']:.4f}; "
      f"population SD {s['sd_population']:.4f})")
    A(f"- 95% CI (bootstrap, 20,000 resamples): **{fmt_ci(s['ci95_bootstrap'], 4)}**")
    A(f"- 95% CI (Student t, df = {s['n_seeds']-1}): {fmt_ci(s['ci95_t'], 4)}")
    A(f"- Effect size d_z = {s['cohens_dz']:.3f}, 95% CI {fmt_ci(s['cohens_dz_ci95_bootstrap'])}")
    A(f"- Wilcoxon signed-rank (exact): p = {s['wilcoxon_signed_rank']['p_value']:.4g}; "
      f"one-sample t: t({s['one_sample_t']['df']}) = {s['one_sample_t']['t']:.3f}, "
      f"p = {s['one_sample_t']['p_value']:.4g}")
    A(f"- Sign test: {s['sign_test']['n_positive']}/{s['sign_test']['n_nonzero']} seeds positive, "
      f"p = {s['sign_test']['p_value']:.4g}")
    A(f"- Coefficient of variation = {s['coefficient_of_variation']:.2f}")

    A("\n## 2. LLM-judged outcome — per-persona A-B (single seed 42, N = 10 personas)\n")
    A(f"- Mean A-B = **{p['mean']:+.4f}** (SD {p['sd_sample']:.4f}, median {p['median']:+.4f})")
    A(f"- 95% CI (bootstrap): **{fmt_ci(p['ci95_bootstrap'], 4)}**; "
      f"95% CI (t): {fmt_ci(p['ci95_t'], 4)}")
    A(f"- Effect size d_z = {p['cohens_dz']:.3f}, 95% CI {fmt_ci(p['cohens_dz_ci95_bootstrap'])}")
    A(f"- Wilcoxon signed-rank (exact): p = {p['wilcoxon_signed_rank']['p_value']:.4g}")
    A(f"- Sign test: {p['sign_test']['n_positive']}/{p['sign_test']['n_nonzero']} personas positive, "
      f"p = {p['sign_test']['p_value']:.4g}")
    A("\n| PID | Label | Delta-SRR (A) | Delta-SRR (B) | A-B |")
    A("|---|---|---|---|---|")
    for r in p["per_persona"]:
        A(f"| {r['pid']} | {r['label']} | {r['delta_a']:+.3f} | {r['delta_b']:+.3f} | {r['diff']:+.3f} |")

    A("\n## 3. SRR instrument validation (N = 70)\n")
    A(f"- Cohen's kappa = **{i['cohens_kappa']:.3f}**")
    A(f"  - 95% CI (bootstrap): **{fmt_ci(i['kappa_ci95_bootstrap'])}**")
    A(f"  - 95% CI (asymptotic, Fleiss et al. 1969): {fmt_ci(i['kappa_ci95_analytic'])} "
      f"(SE = {i['kappa_se_fleiss1969']:.3f})")
    A(f"- Observed agreement p_o = {i['observed_agreement_po']:.3f}; "
      f"chance agreement p_e = {i['expected_agreement_pe']:.3f}")
    A(f"- PABAK = {i['pabak']:.3f}; prevalence index = {i['prevalence_index']:.3f}; "
      f"bias index = {i['bias_index']:.3f}")
    A(f"- Accuracy {i['accuracy']:.3f} {fmt_ci(i['accuracy_ci95_wilson'])}")
    A(f"- Precision {i['precision']:.3f} {fmt_ci(i['precision_ci95_wilson'])}")
    A(f"- Recall {i['recall']:.3f} {fmt_ci(i['recall_ci95_wilson'])}")
    A(f"- F1 {i['f1']:.3f} {fmt_ci(i['f1_ci95_bootstrap'])}")
    A(f"- McNemar exact test of marginal homogeneity: p = {i['mcnemar_exact_p']:.4g} "
      f"(FP = {i['confusion']['FP']}, FN = {i['confusion']['FN']})")

    A("\n## 4. Multiplier regimes (paired RNG, single seed, 10 personas)\n")
    A("| Regime | mult (H/M/L) | n | Mean A-B | 95% CI (bootstrap) | d_z | Wilcoxon p |")
    A("|---|---|---|---|---|---|---|")
    for name, r in res["regimes"].items():
        m = r["multipliers"]
        dz = "n/a" if r["cohens_dz"] is None else f"{r['cohens_dz']:.2f}"
        wp = "n/a" if r["wilcoxon_p"] is None else f"{r['wilcoxon_p']:.4g}"
        A(f"| {name} | {m['high']}/{m['mid']}/{m['low']} | {r['n_personas']} | "
          f"{r['mean']:+.4f} | {fmt_ci(r['ci95_bootstrap'], 4)} | {dz} | {wp} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    res = {
        "generated_at": "2026-09-01",
        "purpose": "JAIHC major revision, Reviewer 1 comments #6 and #8",
        "n_bootstrap": N_BOOT,
        "persona_level": analyse_persona_level(),
        "seed_level": analyse_seed_level(),
        "instrument": analyse_instrument(),
        "regimes": analyse_regimes(),
    }
    (OUT / "A1_statistics.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(res, OUT / "A1_statistics.md")
    print((OUT / "A1_statistics.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
