"""
A15_fig4_regenerate.py
======================
Redraws Figure 4 (latent skill growth curves) without the two endpoint
annotation arrows, per Reviewer 3's minor point 6.

Why a separate script
---------------------
The production figure generator, python/generate_figures_ext_study1_fixed.py, is
the script that produced the submitted figures, so it is imported here and left
unmodified. This script reuses its style constants and its data loading, redraws
the one panel, and writes the result into the manuscript's figure directory after
backing up the existing file. Everything other than the two arrows is unchanged:
same colours, same line weights, same shading, same axis limits.

The arrows pointed at the session-14 condition means from unrelated positions and
carried no information. The endpoint values they labelled are now stated in the
caption instead, and the caption also states the seed, that the thin lines are the
ten individual personas, and that the quantity plotted is the latent state of
Equation (7) rather than the judged SRR.

Usage
-----
  python3 A15_fig4_regenerate.py

Author: Keito Inoshita
Date  : 2026-11-20
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PYDIR = PROJECT / "python"
SUMMARY = (PROJECT / "data" / "processed" / "ext_study1_fixed" / "results"
           / "summary_statistics_ext_study1_fixed.json")
FIGDIR = HERE.parent / "03_manuscript" / "figures"
STEM = "ext_study1_fixed_fig4_latent_skill"

sys.path.insert(0, str(PYDIR))
import generate_figures_ext_study1_fixed as gen   # style constants only; not modified


def main():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    personas = summary["personas"]
    pids = list(personas.keys())
    n = gen.N_SESSIONS
    x = list(range(1, n + 1))

    traj_a = [personas[p]["condition_adaptive_fading"]["latent_skill_trajectory"] for p in pids]
    traj_b = [personas[p]["condition_fixed_high"]["latent_skill_trajectory"] for p in pids]
    mean_a = [gen.safe_mean([traj_a[i][s] for i in range(len(pids))]) for s in range(n)]
    mean_b = [gen.safe_mean([traj_b[i][s] for i in range(len(pids))]) for s in range(n)]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i in range(len(pids)):
        ax.plot(x, traj_a[i], lw=0.8, alpha=0.35, color=gen.COLOR_A, linestyle="-")
    ax.plot(x, mean_a, color=gen.COLOR_A, lw=2.6, marker="o", markersize=6,
            label=gen.COND_LABELS["adaptive-fading"] + " (mean)")
    ax.plot(x, mean_b, color=gen.COLOR_B, lw=2.6, marker="s", markersize=6,
            linestyle="--", label=gen.COND_LABELS["fixed-high"] + " (mean)")
    for i in range(len(pids)):
        ax.plot(x, traj_b[i], lw=0.8, alpha=0.25, color=gen.COLOR_B, linestyle="--")

    ax.axvspan(1, 7, alpha=0.07, color="gray")
    ax.axvspan(8, 14, alpha=0.07, color="steelblue")
    ax.axvline(7.5, color="gray", linestyle=":", lw=1.1, alpha=0.6)
    ax.text(4, -0.04, "Early (S1–7)", ha="center", fontsize=14, color="gray")
    ax.text(11, -0.04, "Late (S8–14)", ha="center", fontsize=14, color="steelblue")

    # The two endpoint annotation arrows of the previous version are deliberately
    # omitted here (Reviewer 3, minor 6); the values appear in the caption.

    ax.set_xlabel("Session")
    ax.set_ylabel("Latent Skill (model-internal)")
    ax.set_xticks(x)
    ax.set_ylim(-0.07, 1.08)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    gen.add_synthetic_note(fig)
    plt.tight_layout(rect=[0, 0, 1, 1])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_pdf = FIGDIR / f"{STEM}.pdf"
    if out_pdf.exists():
        bak = FIGDIR / f"{STEM}.pdf.bak-{stamp}"
        shutil.copy2(out_pdf, bak)
        print(f"backed up existing figure to {bak.name}")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    fig.savefig(FIGDIR / f"{STEM}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_pdf}")
    print(f"endpoint means for the caption: A = {mean_a[-1]:.3f}, B = {mean_b[-1]:.3f}")


if __name__ == "__main__":
    main()
