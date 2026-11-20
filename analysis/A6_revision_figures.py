"""
A6_revision_figures.py
======================
Figures added or replaced for the JAIHC major revision.

  Fig. R1  Multiplier regimes at a matched sample size, 20 paired-RNG seeds.
           Replaces the submitted Figure 5 (seed distribution), which showed the
           baseline regime only and under the unpaired design.
           -> Reviewer 1 #4, #8; Editor (accurate reporting).

  Fig. R2  Threshold grid: mean A-B over 48 (theta_low, theta_high) pairs, and the
           flat-regime null over the same grid.
           -> Reviewer 1 #3.

  Fig. R3  Window-width sweep at the default thresholds (controller-faithful).
           -> Reviewer 1 #3.

  Fig. R4  Cross-model judge agreement: kappa against the human annotator per model
           family, and the between-judge kappa matrix.
           -> Reviewer 1 #5, #7.

  Fig. R5  The headline A-B contrast recomputed under four independent judges.
           -> Reviewer 1 #7.

  Fig. R6  SRR operating point against the independent dataset gold (N = 300).
           -> Reviewer 1 #5, #9.

Typography follows the lab convention: Times New Roman with STIX mathtext,
English labels only, 300 dpi, colour-blind-safe (Wong 2011) palette.

Author: Keito Inoshita
Date  : 2026-09-01
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE.parent / "05_figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Wong (2011) colour-blind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#666666"


def save(fig, stem: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .png")


# ── Fig. R1 — regimes at matched sample size ─────────────────────────────────

def fig_r1(a2):
    order = ["baseline", "compressed", "flat", "reversed"]
    colours = {"baseline": BLUE, "compressed": SKY, "flat": GREY, "reversed": VERMILLION}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    for i, name in enumerate(order):
        vals = np.array(a2["S1"][name]["per_seed_paired"], dtype=float)
        x = np.random.default_rng(7).normal(i, 0.055, size=len(vals))
        ax1.scatter(x, vals, s=26, color=colours[name], alpha=0.65,
                    edgecolor="white", linewidth=0.5, zorder=3)
        s = a2["S1"][name]["summary"]
        ax1.errorbar(i, s["mean"],
                     yerr=[[s["mean"] - s["ci95_t"][0]], [s["ci95_t"][1] - s["mean"]]],
                     fmt="o", color="black", markersize=7, capsize=5,
                     linewidth=1.8, zorder=4)
        ax1.annotate(f"{s['mean']:+.3f}", (i, s["mean"]), textcoords="offset points",
                     xytext=(16, 0), fontsize=11, va="center", fontweight="bold")
    ax1.axhline(0, color="black", linewidth=0.9, linestyle="--", alpha=0.6)
    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels([f"{n.capitalize()}\n"
                         f"({a2['S1'][n]['multipliers']['high']}/"
                         f"{a2['S1'][n]['multipliers']['mid']}/"
                         f"{a2['S1'][n]['multipliers']['low']})" for n in order])
    ax1.set_ylabel(r"Mean $\Delta$SRR difference (A $-$ B)")
    ax1.set_title("(a) Mean difference by multiplier regime",
                  fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linewidth=0.6)

    base_p = np.array(a2["S1"]["baseline"]["per_seed_paired"], dtype=float)
    base_u = np.array(a2["S1"]["baseline"]["per_seed_unpaired"], dtype=float)
    bins = np.linspace(min(base_u.min(), base_p.min()) - 0.02,
                       max(base_u.max(), base_p.max()) + 0.02, 14)
    ax2.hist(base_u, bins=bins, color=ORANGE, alpha=0.55, label="Unpaired RNG", zorder=2)
    ax2.hist(base_p, bins=bins, color=BLUE, alpha=0.55, label="Paired RNG", zorder=3)
    ax2.axvline(base_u.mean(), color=ORANGE, linewidth=2, linestyle="--", zorder=4)
    ax2.axvline(base_p.mean(), color=BLUE, linewidth=2, zorder=5)
    ax2.axvline(0, color="black", linewidth=0.9, linestyle=":", alpha=0.7)
    ax2.set_xlabel(r"Mean $\Delta$SRR difference (A $-$ B)")
    ax2.set_ylabel("Seeds")
    ax2.set_title("(b) Baseline regime, paired against unpaired RNG",
                  fontweight="bold")
    ax2.legend(frameon=False, loc="upper right", fontsize=10)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.20)
    # The paired and unpaired means and standard deviations are stated in the
    # body text, so no summary is repeated inside the figure.
    save(fig, "fig_R1_regimes_paired_20seeds")


# ── Fig. R2 — threshold grid ─────────────────────────────────────────────────

def fig_r2(a2):
    lows = a2["S2"]["theta_low_values"]
    highs = a2["S2"]["theta_high_values"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    for k, (ax, regime, title) in enumerate(zip(
            axes, ("baseline", "flat"),
            ("(a) Baseline multipliers (0.5 / 1.2 / 1.8)",
             "(b) Flat multipliers (1.0 / 1.0 / 1.0)"))):
        cells = a2["S2"]["grid"][regime]
        M = np.full((len(lows), len(highs)), np.nan)
        for c in cells:
            M[lows.index(c["theta_low"]), highs.index(c["theta_high"])] = c["mean"]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
        for i in range(len(lows)):
            for j in range(len(highs)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center",
                            fontsize=8.5,
                            color="white" if abs(M[i, j]) > 0.10 else "black")
        ax.set_xticks(range(len(highs)))
        ax.set_xticklabels([f"{h:.2f}" for h in highs])
        ax.set_yticks(range(len(lows)))
        ax.set_yticklabels([f"{l:.2f}" for l in lows])
        ax.set_xlabel(r"$\theta_{\mathrm{mid \to low}}$")
        if k == 0:
            ax.set_ylabel(r"$\theta_{\mathrm{high \to mid}}$")
        ax.set_title(title, fontweight="bold")
        # mark the deployed setting
        ax.add_patch(plt.Rectangle((highs.index(0.65) - 0.5, lows.index(0.35) - 0.5),
                                   1, 1, fill=False, edgecolor="black", linewidth=2.4))
        ax.spines[:].set_visible(True)
        if k == 1:
            fig.colorbar(im, ax=axes.tolist(), fraction=0.028, pad=0.02,
                         label=r"Mean A $-$ B")
    save(fig, "fig_R2_threshold_grid")


# ── Fig. R3 — window sweep ───────────────────────────────────────────────────

def fig_r3(a2):
    rows_b = a2["S3b"]["baseline"]
    rows_f = a2["S3b"]["flat"]
    w = [r["window"] for r in rows_b]
    m = np.array([r["mean"] for r in rows_b])
    lo = np.array([r["ci95_t"][0] for r in rows_b])
    hi = np.array([r["ci95_t"][1] for r in rows_b])
    mf = np.array([r["mean"] for r in rows_f])

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.fill_between(w, lo, hi, color=BLUE, alpha=0.18, label="95% CI (baseline)")
    ax.plot(w, m, "o-", color=BLUE, linewidth=2, markersize=6,
            label="Baseline multipliers")
    ax.plot(w, mf, "s--", color=GREY, linewidth=1.8, markersize=5,
            label="Flat multipliers (null)")
    ax.axhline(0, color="black", linewidth=0.9, linestyle=":", alpha=0.7)
    ax.axvline(5, color=VERMILLION, linewidth=1.6, linestyle="--", alpha=0.8)
    ax.set_ylim(-0.008, max(hi) * 1.22)
    ax.text(5.25, max(hi) * 1.13, "deployed $W = 5$", fontsize=11,
            color=VERMILLION, va="center")
    ax.set_xlabel("Moving-average window $W$ (attempted sessions)")
    ax.set_ylabel(r"Mean $\Delta$SRR difference (A $-$ B)")
    ax.set_xticks(w)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.10))
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    save(fig, "fig_R3_window_sweep")


# ── Fig. R4 — cross-model agreement ──────────────────────────────────────────

def fig_r4(a3):
    b1 = a3["b1"]
    judges = list(b1["vs_human"].keys())
    short = {"gpt-5.4-mini": "GPT-5.4-mini\nOpenAI",
             "claude-sonnet-4-5": "Claude\nSonnet 4.5\nAnthropic",
             "gemini-2.5-flash": "Gemini\n2.5 Flash\nGoogle",
             "qwen3-235b-a22b": "Qwen3-235B\nopen weights"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6),
                                   gridspec_kw={"width_ratios": [1.05, 1]})

    ks = [b1["vs_human"][j]["kappa"] for j in judges]
    los = [b1["vs_human"][j]["kappa_ci95"][0] for j in judges]
    his = [b1["vs_human"][j]["kappa_ci95"][1] for j in judges]
    mv = b1["majority_vote_vs_human"]
    labels = [short.get(j, j) for j in judges] + ["Majority\nof four"]
    ks.append(mv["kappa"]); los.append(mv["kappa_ci95"][0]); his.append(mv["kappa_ci95"][1])
    cols = [ORANGE, BLUE, GREEN, PURPLE, GREY]

    x = np.arange(len(labels))
    ax1.bar(x, ks, color=cols, alpha=0.85, width=0.62, zorder=3)
    ax1.errorbar(x, ks, yerr=[np.array(ks) - np.array(los), np.array(his) - np.array(ks)],
                 fmt="none", ecolor="black", capsize=4, linewidth=1.4, zorder=4)
    fl = b1["fleiss_kappa_llm_judges"]
    ax1.axhline(fl, color=VERMILLION, linewidth=1.8, linestyle="--", zorder=5)
    ax1.text(len(labels) - 0.4, fl + 0.02,
             f"Fleiss' $\\kappa$ among judges = {fl:.3f}",
             ha="right", fontsize=10.5, color=VERMILLION, fontweight="bold")
    for xi, k, h in zip(x, ks, his):
        ax1.text(xi, h + 0.02, f"{k:.3f}", ha="center", fontsize=10,
                 fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, linespacing=1.35)
    ax1.tick_params(axis="x", pad=3)
    ax1.set_ylabel(r"Cohen's $\kappa$ vs. human annotator")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("(a) Agreement with the human annotator",
                  fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linewidth=0.6)

    n = len(judges)
    M = np.full((n, n), np.nan)
    for i, a in enumerate(judges):
        for j, b in enumerate(judges):
            if i == j:
                M[i, j] = 1.0
            else:
                key = f"{a} vs {b}" if f"{a} vs {b}" in b1["pairwise"] else f"{b} vs {a}"
                M[i, j] = b1["pairwise"][key]["kappa"]
    im = ax2.imshow(M, cmap="Blues", vmin=0.3, vmax=1.0)
    for i in range(n):
        for j in range(n):
            ax2.text(j, i, "—" if i == j else f"{M[i, j]:.2f}", ha="center",
                     va="center", fontsize=11,
                     color="white" if M[i, j] > 0.78 else "black")
    tick = [s.split("\n")[0] for s in [short.get(j, j) for j in judges]]
    ax2.set_xticks(range(n)); ax2.set_xticklabels(tick, rotation=30, ha="right", fontsize=9.5)
    ax2.set_yticks(range(n)); ax2.set_yticklabels(tick, fontsize=9.5)
    ax2.set_title(r"(b) Between-judge Cohen's $\kappa$ ($N = 70$)", fontweight="bold")
    ax2.spines[:].set_visible(True)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    save(fig, "fig_R4_crossmodel_agreement")


# ── Fig. R5 — headline contrast under four judges ────────────────────────────

def fig_r5(a3):
    b2 = a3["b2"]
    judges = list(b2["judges"].keys())
    short = {"gpt-5.4-mini": "GPT-5.4-mini\n(OpenAI, original)",
             "claude-sonnet-4-5": "Claude Sonnet 4.5\n(Anthropic)",
             "gemini-2.5-flash": "Gemini 2.5 Flash\n(Google)",
             "qwen3-235b-a22b": "Qwen3-235B\n(open weights)"}
    cols = {"gpt-5.4-mini": ORANGE, "claude-sonnet-4-5": BLUE,
            "gemini-2.5-flash": GREEN, "qwen3-235b-a22b": PURPLE}

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    rng = np.random.default_rng(11)
    for i, j in enumerate(judges):
        r = b2["judges"][j]
        diffs = np.array([p["diff"] for p in r["per_persona"] if p["diff"] is not None])
        ax.scatter(rng.normal(i, 0.06, len(diffs)), diffs, s=34, color=cols[j],
                   alpha=0.6, edgecolor="white", linewidth=0.6, zorder=3)
        se = r["sd_diff"] / np.sqrt(r["n"])
        ax.errorbar(i, r["mean_diff"], yerr=1.96 * se, fmt="D", color="black",
                    markersize=7, capsize=5, linewidth=1.8, zorder=4)
        ax.annotate(f"{r['mean_diff']:+.3f}", (i, r["mean_diff"]),
                    textcoords="offset points", xytext=(18, 0), fontsize=11,
                    va="center", fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.9, linestyle="--", alpha=0.6)
    ax.set_xlim(-0.5, len(judges) - 0.22)
    ax.set_xticks(range(len(judges)))
    ax.set_xticklabels([short.get(j, j) for j in judges], fontsize=10)
    ax.set_ylabel(r"$\Delta$SRR difference (A $-$ B) per persona")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    save(fig, "fig_R5_headline_under_four_judges")


# ── Fig. R6 — operating point on the independent gold ────────────────────────

def fig_r6(a4):
    p = a4["paired"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4),
                                   gridspec_kw={"width_ratios": [1, 1.25]})

    m = p["overall"]
    names = ["Specificity", "Sensitivity", "Precision"]
    vals = [m["specificity"], m["sensitivity_recall"], m["precision"]]
    cis = [m["specificity_ci95"], m["sensitivity_ci95"], m["precision_ci95"]]
    cols = [GREEN, VERMILLION, BLUE]
    y = np.arange(len(names))[::-1]
    ax1.barh(y, vals, color=cols, alpha=0.85, height=0.5, zorder=3)
    ax1.errorbar(vals, y, xerr=[[v - c[0] for v, c in zip(vals, cis)],
                                [c[1] - v for v, c in zip(vals, cis)]],
                 fmt="none", ecolor="black", capsize=4, linewidth=1.4, zorder=4)
    for yi, v, c in zip(y, vals, cis):
        ax1.text(c[1] + 0.025, yi, f"{v:.3f}", va="center", fontsize=11,
                 fontweight="bold")
    ax1.set_yticks(y); ax1.set_yticklabels(names)
    ax1.set_xlim(0, 1.15); ax1.set_xticks(np.arange(0, 1.01, 0.25))
    ax1.set_xlabel("Rate")
    ax1.set_title(f"(a) Operating point, $N = {m['n']}$", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25, linewidth=0.6)

    strat = p["by_strategy"]
    order = sorted(strat, key=lambda s: -strat[s]["srr_fire_rate"])
    x = np.arange(len(order))
    rates = [strat[s]["srr_fire_rate"] for s in order]
    lo = [strat[s]["srr_fire_rate_ci95"][0] for s in order]
    hi = [strat[s]["srr_fire_rate_ci95"][1] for s in order]
    inscope = [strat[s]["gold_positive"] > 0 for s in order]
    bar_cols = [BLUE if s else GREY for s in inscope]
    ax2.bar(x, rates, color=bar_cols, alpha=0.85, width=0.6, zorder=3)
    ax2.errorbar(x, rates, yerr=[np.array(rates) - np.array(lo),
                                 np.array(hi) - np.array(rates)],
                 fmt="none", ecolor="black", capsize=4, linewidth=1.3, zorder=4)
    ax2.set_ylim(0, max(hi) * 1.14)
    for xi, s in zip(x, order):
        ax2.text(xi, strat[s]["srr_fire_rate"] / 2, f"n = {strat[s]['n']}",
                 ha="center", va="center", fontsize=9.5, color="white",
                 fontweight="bold", zorder=5)
        ax2.text(xi, max(hi) * 1.055, f"{strat[s]['srr_fire_rate']:.3f}",
                 ha="center", fontsize=10, color="black")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("_", "\n") for s in order], fontsize=10)
    ax2.set_ylabel("SRR firing rate")
    ax2.set_title("(b) SRR firing rate by annotated reframing strategy",
                  fontweight="bold", fontsize=12)
    ax2.grid(axis="y", alpha=0.25, linewidth=0.6)
    save(fig, "fig_R6_external_gold_operating_point")


def main():
    a2 = json.loads((RES / "A2_parameter_sensitivity.json").read_text(encoding="utf-8"))
    a3 = json.loads((RES / "A3_crossmodel.json").read_text(encoding="utf-8"))
    a4 = json.loads((RES / "A4_external_gold.json").read_text(encoding="utf-8"))
    print("Generating revision figures ...")
    fig_r1(a2)
    fig_r2(a2)
    fig_r3(a2)
    fig_r4(a3)
    fig_r5(a3)
    fig_r6(a4)
    print(f"\nAll figures in {FIG}")


if __name__ == "__main__":
    main()
