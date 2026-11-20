"""
A2_parameter_sensitivity.py
===========================
JAIHC major revision — Reviewer 1, comments #3 and #4.

  #3 "Justify the Scaffolding Parameters ... the choices of 0.35 and 0.65 and
      the five-session window require theoretical or empirical support.
      Additional sensitivity testing would demonstrate whether the system
      remains stable when these important control parameters are modified."
  #4 "Strengthen the Sensitivity Analysis ... the observed advantage depends
      strongly on assumptions regarding attempt multipliers."

Three analyses are produced.

  (S1) Multiplier regimes at MATCHED sample size.
       The submitted Table 4 reported the baseline regime over 20 RNG seeds but
       the other three regimes over a single seed (10 personas). The "Seeds"
       column of that table therefore mixed two different units, and the four
       rows were not directly comparable. Here all four regimes are re-run over
       the same 20 paired-RNG seeds so that the comparison is like-for-like.

  (S2) Scaffolding threshold grid.
       theta_low in {0.20 ... 0.50}, theta_high in {0.50 ... 0.80}, with
       theta_low < theta_high, under the baseline and the flat regime.
       Uses the same observed-skill proxy as the published sensitivity analysis
       (observed skill tracks latent skill), so S2 is directly comparable to the
       published +0.081.

  (S3) Threshold x moving-average-window grid, controller-faithful.
       The published proxy sets observed_skill = latent_skill, under which the
       window width W is inert by construction. To make W a live parameter, S3
       reproduces the deployed controller of Eq. (3): observed skill is the mean
       session-level SRR over the most recent W *attempted* sessions, with
       no-attempt sessions carried forward. S3 therefore has its own baseline
       cell (0.35 / 0.65, W = 5) and is NOT numerically comparable to S1/S2.

No LLM is called: all three analyses use the model-level ground-truth proxy SRR,
exactly as the published sensitivity analysis does.

Author: Keito Inoshita
Date  : 2026-09-01
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

# ── Constants shared with the published pipeline ─────────────────────────────

N_SESSIONS = 14
EXPERIMENT_SEED = 42
N_SEEDS = 20
DRAWS_PER_RUN = N_SESSIONS * 8

PERSONAS = [
    {"id": "P1",  "label": "Novice, steady growth",       "latent_skill_0": 0.10, "alpha": 0.10, "alpha_passive": 0.020, "beta": 0.010, "p_attempt_base": 0.30, "neg_tendency": 1.5},
    {"id": "P2",  "label": "Novice, stagnant",            "latent_skill_0": 0.08, "alpha": 0.06, "alpha_passive": 0.010, "beta": 0.020, "p_attempt_base": 0.20, "neg_tendency": 2.0},
    {"id": "P3",  "label": "Intermediate, stable growth", "latent_skill_0": 0.25, "alpha": 0.08, "alpha_passive": 0.020, "beta": 0.010, "p_attempt_base": 0.40, "neg_tendency": 1.0},
    {"id": "P4",  "label": "Novice, high-responsive",     "latent_skill_0": 0.10, "alpha": 0.12, "alpha_passive": 0.030, "beta": 0.010, "p_attempt_base": 0.35, "neg_tendency": 1.5},
    {"id": "P5",  "label": "Intermediate, cautious",      "latent_skill_0": 0.18, "alpha": 0.07, "alpha_passive": 0.015, "beta": 0.015, "p_attempt_base": 0.30, "neg_tendency": 1.5},
    {"id": "P6",  "label": "Advanced, high-autonomous",   "latent_skill_0": 0.35, "alpha": 0.08, "alpha_passive": 0.015, "beta": 0.010, "p_attempt_base": 0.50, "neg_tendency": 0.8},
    {"id": "P7",  "label": "Novice, high-negativity",     "latent_skill_0": 0.08, "alpha": 0.08, "alpha_passive": 0.020, "beta": 0.015, "p_attempt_base": 0.22, "neg_tendency": 2.5},
    {"id": "P8",  "label": "Intermediate, fluctuating",   "latent_skill_0": 0.15, "alpha": 0.10, "alpha_passive": 0.010, "beta": 0.030, "p_attempt_base": 0.35, "neg_tendency": 1.8},
    {"id": "P9",  "label": "Novice, passive-observer",    "latent_skill_0": 0.10, "alpha": 0.08, "alpha_passive": 0.040, "beta": 0.010, "p_attempt_base": 0.18, "neg_tendency": 1.2},
    {"id": "P10", "label": "Intermediate, rapid-growth",  "latent_skill_0": 0.15, "alpha": 0.14, "alpha_passive": 0.020, "beta": 0.010, "p_attempt_base": 0.42, "neg_tendency": 1.0},
]

REGIMES = {
    "baseline":   {"high": 0.5, "mid": 1.2, "low": 1.8},
    "compressed": {"high": 0.8, "mid": 1.0, "low": 1.2},
    "flat":       {"high": 1.0, "mid": 1.0, "low": 1.0},
    "reversed":   {"high": 1.8, "mid": 1.2, "low": 0.5},
}

DEFAULT_THETA_LOW = 0.35     # high -> mid
DEFAULT_THETA_HIGH = 0.65    # mid  -> low
DEFAULT_W = 5


# ── Model primitives (verbatim from ext_sensitivity_analysis.py) ─────────────

def scaffold_level(observed: float, th_lo: float, th_hi: float) -> str:
    if observed < th_lo:
        return "high"
    if observed < th_hi:
        return "mid"
    return "low"


def p_success_of(latent: float) -> float:
    return max(0.05, min(0.95, latent ** 0.7))


def update_latent(latent, did, success, alpha, alpha_passive, beta):
    delta = 0.0
    if did and success:
        delta += alpha
    elif did and not success:
        delta += alpha * 0.3 - beta
    else:
        delta += alpha_passive
    return max(0.0, min(1.0, latent + delta))


def srr_gt(did: bool, success: bool, neg: int):
    if neg == 0:
        return None
    if not did:
        return 0.0
    return 1.0 if success else 0.0


def deterministic_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


def shared_draws(pid: str, global_seed: int) -> list:
    """Same paired-RNG draw pool construction as the published analysis."""
    base = global_seed + deterministic_hash(pid) % 10000
    rng = random.Random(base)
    return [rng.random() for _ in range(DRAWS_PER_RUN)]


# ── Simulator ────────────────────────────────────────────────────────────────

def run_from_draws(draws, persona, condition, mult, th_lo, th_hi,
                   window=None, controller_faithful=False):
    """
    Simulate 14 sessions from a fixed draw stream.

    controller_faithful=False  -> observed skill = latent skill (published proxy;
                                  W is inert, S1/S2 use this).
    controller_faithful=True   -> observed skill = mean session SRR over the most
                                  recent `window` attempted sessions, carried
                                  forward when no attempt occurs (Eq. 3; S3).
    """
    latent = persona["latent_skill_0"]
    observed = persona["latent_skill_0"]
    attempted_srr: list[float] = []
    series = []
    i = 0
    n = len(draws)

    for _ in range(N_SESSIONS):
        lvl = "high" if condition == "fixed-high" else scaffold_level(observed, th_lo, th_hi)
        p = min(0.95, max(0.0, persona["p_attempt_base"] * mult[lvl] + 0.3 * latent))

        did = draws[i % n] < p
        i += 1
        if did:
            success = draws[i % n] < p_success_of(latent)
            i += 1
        else:
            success = False

        adj = max(0.1, persona["neg_tendency"] * (1.0 - 0.4 * latent))
        L = math.exp(-adj)
        k, pp = 0, 1.0
        while pp > L:
            k += 1
            pp *= draws[i % n]
            i += 1
        neg = max(0, min(3, k - 1))

        s = srr_gt(did, success, neg)
        series.append(s)

        latent = update_latent(latent, did, success, persona["alpha"],
                               persona["alpha_passive"], persona["beta"])

        if controller_faithful:
            # Only sessions in which the user actually attempted enter the average.
            if did and s is not None:
                attempted_srr.append(s)
            if attempted_srr:
                observed = float(np.mean(attempted_srr[-window:]))
            # else: carry the previous observed value forward
        else:
            observed = latent

    early = [v for j, v in enumerate(series) if j < 7 and v is not None]
    late = [v for j, v in enumerate(series) if j >= 7 and v is not None]
    if not early or not late:
        return None
    return sum(late) / len(late) - sum(early) / len(early)


def mean_advantage(mult, th_lo, th_hi, global_seed, window=None, controller_faithful=False):
    """Mean A-B across the 10 personas for one RNG seed, PAIRED (shared draw stream)."""
    diffs = []
    for persona in PERSONAS:
        d = shared_draws(persona["id"], global_seed)
        a = run_from_draws(d, persona, "adaptive-fading", mult, th_lo, th_hi,
                           window, controller_faithful)
        b = run_from_draws(d, persona, "fixed-high", mult, th_lo, th_hi,
                           window, controller_faithful)
        if a is not None and b is not None:
            diffs.append(a - b)
    return (float(np.mean(diffs)) if diffs else float("nan")), diffs


def mean_advantage_unpaired(mult, th_lo, th_hi, global_seed):
    """
    Reproduction of the multi-seed analysis actually executed for the submitted
    manuscript (`run_multiseed_analysis` in python/ext_sensitivity_analysis.py).

    That function offsets the RNG seed by a per-CONDITION hash, so conditions A
    and B consume DIFFERENT random streams. It is therefore an unpaired design,
    although the submitted manuscript described the resulting +0.081 as a paired
    result. This reproduction is retained so that the discrepancy is auditable.
    """
    diffs = []
    off_a = deterministic_hash("adaptive-fading") % 10000
    off_b = deterministic_hash("fixed-high") % 10000
    for persona in PERSONAS:
        ph = deterministic_hash(persona["id"]) % 10000
        rng_a = random.Random(global_seed + ph + off_a)
        rng_b = random.Random(global_seed + ph + off_b)
        da = [rng_a.random() for _ in range(DRAWS_PER_RUN * 4)]
        db = [rng_b.random() for _ in range(DRAWS_PER_RUN * 4)]
        a = run_from_draws(da, persona, "adaptive-fading", mult, th_lo, th_hi)
        b = run_from_draws(db, persona, "fixed-high", mult, th_lo, th_hi)
        if a is not None and b is not None:
            diffs.append(a - b)
    return (float(np.mean(diffs)) if diffs else float("nan")), diffs


def seed_list():
    """Same seed ladder as the published multi-seed analysis (0, 1000, ..., 19000)."""
    return [i * 1000 for i in range(N_SEEDS)]


def summarise(vals):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    out = {"n": int(len(v)), "mean": float(v.mean()),
           "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
           "median": float(np.median(v)),
           "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum()),
           "n_zero": int((v == 0).sum())}
    if len(v) > 1 and out["sd"] > 0:
        crit = stats.t.ppf(0.975, df=len(v) - 1)
        se = out["sd"] / math.sqrt(len(v))
        out["ci95_t"] = [out["mean"] - crit * se, out["mean"] + crit * se]
        out["cohens_dz"] = out["mean"] / out["sd"]
        out["wilcoxon_p"] = float(stats.wilcoxon(v, alternative="two-sided",
                                                 zero_method="wilcox",
                                                 method="exact").pvalue)
    else:
        out["ci95_t"] = [out["mean"], out["mean"]]
        out["cohens_dz"] = None
        out["wilcoxon_p"] = None
    return out


# ── S1: all four regimes at matched sample size (20 seeds) ───────────────────

def s1_regimes_matched():
    res = {}
    for name, mult in REGIMES.items():
        per_seed = [mean_advantage(mult, DEFAULT_THETA_LOW, DEFAULT_THETA_HIGH, s)[0]
                    for s in seed_list()]
        per_seed_unpaired = [mean_advantage_unpaired(mult, DEFAULT_THETA_LOW,
                                                     DEFAULT_THETA_HIGH, s)[0]
                             for s in seed_list()]
        res[name] = {"multipliers": mult,
                     "per_seed_paired": per_seed,
                     "summary": summarise(per_seed),
                     "per_seed_unpaired": per_seed_unpaired,
                     "summary_unpaired": summarise(per_seed_unpaired)}
        print(f"  [S1] {name:11s} paired mean={res[name]['summary']['mean']:+.4f} "
              f"({res[name]['summary']['n_positive']}/{N_SEEDS} A>B) | "
              f"unpaired mean={res[name]['summary_unpaired']['mean']:+.4f} "
              f"({res[name]['summary_unpaired']['n_positive']}/{N_SEEDS} A>B)")
    return res


# ── S2: threshold grid (published proxy) ─────────────────────────────────────

def s2_threshold_grid():
    lows = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    highs = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    grid = {}
    for regime in ("baseline", "flat"):
        mult = REGIMES[regime]
        cells = []
        for lo in lows:
            for hi in highs:
                if lo >= hi:
                    continue
                per_seed = [mean_advantage(mult, lo, hi, s)[0] for s in seed_list()]
                summ = summarise(per_seed)
                cells.append({"theta_low": lo, "theta_high": hi, **summ})
        grid[regime] = cells
        means = [c["mean"] for c in cells]
        print(f"  [S2] {regime:9s} {len(cells)} cells, mean A-B range "
              f"[{min(means):+.4f}, {max(means):+.4f}]")
    return {"theta_low_values": lows, "theta_high_values": highs, "grid": grid}


# ── S3: threshold x window grid (controller-faithful) ────────────────────────

def s3_window_grid():
    lows = [0.25, 0.30, 0.35, 0.40, 0.45]
    highs = [0.55, 0.60, 0.65, 0.70, 0.75]
    windows = [3, 5, 7, 10, 14]
    grid = {}
    for regime in ("baseline", "flat"):
        mult = REGIMES[regime]
        cells = []
        for w in windows:
            for lo in lows:
                for hi in highs:
                    per_seed = [mean_advantage(mult, lo, hi, s, window=w,
                                               controller_faithful=True)[0]
                                for s in seed_list()]
                    summ = summarise(per_seed)
                    cells.append({"window": w, "theta_low": lo, "theta_high": hi, **summ})
        grid[regime] = cells
        means = [c["mean"] for c in cells]
        print(f"  [S3] {regime:9s} {len(cells)} cells, mean A-B range "
              f"[{min(means):+.4f}, {max(means):+.4f}]")
    return {"theta_low_values": lows, "theta_high_values": highs,
            "window_values": windows, "grid": grid}


# ── S3b: marginal effect of W at the default thresholds ──────────────────────

def s3b_window_marginal():
    out = {}
    for regime in ("baseline", "flat"):
        mult = REGIMES[regime]
        rows = []
        for w in [2, 3, 4, 5, 6, 7, 8, 10, 12, 14]:
            per_seed = [mean_advantage(mult, DEFAULT_THETA_LOW, DEFAULT_THETA_HIGH,
                                       s, window=w, controller_faithful=True)[0]
                        for s in seed_list()]
            rows.append({"window": w, **summarise(per_seed)})
        out[regime] = rows
    return out


# ── Reporting ────────────────────────────────────────────────────────────────

def write_markdown(res, path: Path):
    L = []
    A = L.append
    A("# A2 — Sensitivity of the fading controller to its own parameters\n")
    A("Reviewer 1, comments #3 (parameter justification) and #4 (sensitivity depth).\n")
    A("Ground-truth proxy SRR throughout; no LLM judgment, no API call.\n")

    A("\n## S1. Four multiplier regimes at a matched sample size (20 paired-RNG seeds)\n")
    A("The submitted Table 4 reported the baseline over 20 seeds and the other three "
      "regimes over a single seed (10 personas), so its `Seeds` column mixed two units "
      "and the rows were not comparable. All four regimes are re-run here over the same "
      "20 seeds.\n")
    A("### S1a. Paired RNG (identical draw stream for both conditions)\n")
    A("| Regime | mult (H/M/L) | Seeds | Mean A-B | SD | 95% CI | d_z | Wilcoxon p | Seeds A>B |")
    A("|---|---|---|---|---|---|---|---|---|")
    for name, r in res["S1"].items():
        s, m = r["summary"], r["multipliers"]
        dz = "n/a" if s["cohens_dz"] is None else f"{s['cohens_dz']:.2f}"
        wp = "n/a" if s["wilcoxon_p"] is None else f"{s['wilcoxon_p']:.4g}"
        ci = f"[{s['ci95_t'][0]:+.4f}, {s['ci95_t'][1]:+.4f}]"
        A(f"| {name} | {m['high']}/{m['mid']}/{m['low']} | {s['n']} | {s['mean']:+.4f} | "
          f"{s['sd']:.4f} | {ci} | {dz} | {wp} | {s['n_positive']}/{s['n']} |")

    A("\n### S1b. Unpaired RNG — reproduction of the analysis actually run for the submission\n")
    A("`run_multiseed_analysis()` offsets the RNG seed by a per-condition hash, so the two "
      "conditions consume different random streams. The submitted manuscript reported the "
      "resulting +0.081 as a *paired* result; it is not. Both variants are given so the "
      "correction is auditable.\n")
    A("| Regime | mult (H/M/L) | Seeds | Mean A-B | SD | 95% CI | Seeds A>B |")
    A("|---|---|---|---|---|---|---|")
    for name, r in res["S1"].items():
        s, m = r["summary_unpaired"], r["multipliers"]
        ci = f"[{s['ci95_t'][0]:+.4f}, {s['ci95_t'][1]:+.4f}]"
        A(f"| {name} | {m['high']}/{m['mid']}/{m['low']} | {s['n']} | {s['mean']:+.4f} | "
          f"{s['sd']:.4f} | {ci} | {s['n_positive']}/{s['n']} |")

    A("\n## S2. Scaffolding threshold grid (published observed-skill proxy, 20 seeds/cell)\n")
    for regime in ("baseline", "flat"):
        cells = res["S2"]["grid"][regime]
        means = [c["mean"] for c in cells]
        pos = sum(1 for c in cells if c["mean"] > 0)
        A(f"\n**{regime} regime** — {len(cells)} threshold pairs; "
          f"mean A-B ranges [{min(means):+.4f}, {max(means):+.4f}]; "
          f"{pos}/{len(cells)} cells positive.\n")
        A("| theta_low \\ theta_high | " + " | ".join(f"{h:.2f}" for h in res["S2"]["theta_high_values"]) + " |")
        A("|---" * (len(res["S2"]["theta_high_values"]) + 1) + "|")
        for lo in res["S2"]["theta_low_values"]:
            row = [f"**{lo:.2f}**"]
            for hi in res["S2"]["theta_high_values"]:
                c = next((c for c in cells if c["theta_low"] == lo and c["theta_high"] == hi), None)
                row.append("—" if c is None else f"{c['mean']:+.3f}")
            A("| " + " | ".join(row) + " |")

    A("\n## S3. Threshold x window grid (controller-faithful, Eq. 3, 20 seeds/cell)\n")
    A("Under the published proxy the window width W is inert because observed skill is "
      "set equal to latent skill. S3 restores the deployed controller (moving average of "
      "session SRR over the most recent W attempted sessions), so S3 has its own baseline "
      "cell and is not numerically comparable with S1/S2.\n")
    for regime in ("baseline", "flat"):
        cells = res["S3"]["grid"][regime]
        means = [c["mean"] for c in cells]
        pos = sum(1 for c in cells if c["mean"] > 0)
        base = next(c for c in cells if c["window"] == DEFAULT_W
                    and c["theta_low"] == DEFAULT_THETA_LOW
                    and c["theta_high"] == DEFAULT_THETA_HIGH)
        A(f"\n**{regime} regime** — {len(cells)} cells; mean A-B in "
          f"[{min(means):+.4f}, {max(means):+.4f}]; {pos}/{len(cells)} cells positive. "
          f"Default cell (0.35 / 0.65, W = 5): {base['mean']:+.4f} "
          f"(SD {base['sd']:.4f}, {base['n_positive']}/{base['n']} seeds A>B).\n")

    A("\n### S3b. Marginal effect of the window width at the default thresholds\n")
    A("| W | baseline mean A-B | SD | seeds A>B | flat mean A-B |")
    A("|---|---|---|---|---|")
    for row_b, row_f in zip(res["S3b"]["baseline"], res["S3b"]["flat"]):
        A(f"| {row_b['window']} | {row_b['mean']:+.4f} | {row_b['sd']:.4f} | "
          f"{row_b['n_positive']}/{row_b['n']} | {row_f['mean']:+.4f} |")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    print("[S1] regimes at matched sample size ...")
    s1 = s1_regimes_matched()
    print("[S2] threshold grid ...")
    s2 = s2_threshold_grid()
    print("[S3] threshold x window grid (controller-faithful) ...")
    s3 = s3_window_grid()
    print("[S3b] window marginal ...")
    s3b = s3b_window_marginal()

    res = {"generated_at": "2026-09-01",
           "purpose": "JAIHC major revision, Reviewer 1 comments #3 and #4",
           "n_seeds": N_SEEDS, "seeds": seed_list(),
           "S1": s1, "S2": s2, "S3": s3, "S3b": s3b}
    (OUT / "A2_parameter_sensitivity.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(res, OUT / "A2_parameter_sensitivity.md")
    print("\nWrote", OUT / "A2_parameter_sensitivity.md")


if __name__ == "__main__":
    main()
