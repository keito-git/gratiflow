"""
A28_replication_figure.py — what reproduces across runs, drawn
===============================================================
Reads results/A25_replication.json and draws the figure that answers Reviewer 3's
first major point.

(a) The between-condition difference, one point per run, for the published pipeline
    and for the stabilised control signal, with the single submitted run marked.
    The question the panel answers is how far apart two runs of the same pipeline,
    at the same seed, with the same prompts, can land.
(b) The same difference per persona, with the spread across runs, so a reader can
    see which personas carry the run-level number and which are noise.

Colours are the Wong colour-blind-safe palette; all text is Times New Roman.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE / "results" / "A25_replication.json"
FIGDIR = HERE.parent / "03_manuscript" / "figures"
OUT = FIGDIR / "fig_R8_run_to_run"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.9, "savefig.bbox": "tight",
})

BLUE, ORANGE, GREEN, VERM = "#0072B2", "#E69F00", "#009E73", "#D55E00"
GREY = "#5A5A5A"
PIDS = [f"P{i}" for i in range(1, 11)]


def main() -> None:
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    arms = [("E1a_published_pipeline", "the published pipeline", BLUE),
            ("E1b_stabilised_signal", "a gated majority of three", ORANGE)]
    frozen = rep["frozen_run"]["mean_A_minus_B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.1, 4.6),
                                   gridspec_kw={"width_ratios": [1.0, 1.55]})

    # ── (a) run-level difference ────────────────────────────────────────────
    for i, (key, label, col) in enumerate(arms):
        vals = rep[key]["across_runs"]["mean_A_minus_B"].get("values", [])
        if not vals:
            continue
        xs = np.full(len(vals), i) + np.linspace(-0.11, 0.11, len(vals))
        ax1.scatter(xs, vals, s=52, color=col, edgecolor="white", linewidth=0.9,
                    zorder=4, label=f"{label} ($n = {len(vals)}$ runs)")
        m = st.mean(vals)
        ax1.plot([i - 0.26, i + 0.26], [m, m], color=col, linewidth=2.2, zorder=3)
        if len(vals) > 1:
            sd = st.stdev(vals)
            dy = 0.012 if abs(m - frozen) < 0.02 else 0.0
            ax1.annotate(f"SD = {sd:.3f}", (i + 0.29, m + dy), fontsize=10,
                         color=col, va="center", ha="left", zorder=6,
                         bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                                   edgecolor="none", alpha=0.95))
    ax1.axhline(frozen, color=VERM, linestyle="--", linewidth=1.6, zorder=2,
                label=f"the single submitted run = {frozen:+.3f}")
    ax1.axhline(0.0, color=GREY, linewidth=0.8, zorder=1)
    ax1.set_xticks(range(len(arms)))
    ax1.set_xticklabels(["published\npipeline", "stabilised\nsignal"], fontsize=10.5)
    ax1.set_xlim(-0.55, len(arms) - 0.2)
    ax1.set_ylabel(r"$\Delta$SRR, adaptive fading $-$ fixed high", fontsize=11)
    ax1.set_title("(a) One point per run of the whole pipeline",
                  fontweight="bold", fontsize=11.5)
    ax1.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax1.legend(fontsize=9.0, frameon=True, framealpha=0.95, loc="best")

    # ── (b) per persona ─────────────────────────────────────────────────────
    width = 0.36
    for i, (key, label, col) in enumerate(arms):
        pp = rep[key]["per_persona_A_minus_B"]
        means = [pp[p]["mean"] for p in PIDS]
        sds = [pp[p]["sd"] for p in PIDS]
        if all(m is None for m in means):
            continue
        xs = np.arange(len(PIDS)) + (i - 0.5) * width
        mm = [0.0 if m is None else m for m in means]
        ee = [0.0 if s is None else s for s in sds]
        ax2.bar(xs, mm, width=width, color=col, alpha=0.85, edgecolor="white",
                linewidth=0.7, zorder=3, label=label)
        ax2.errorbar(xs, mm, yerr=ee, fmt="none", ecolor="#2A2A2A", elinewidth=1.0,
                     capsize=2.6, zorder=4)
    ax2.axhline(0.0, color=GREY, linewidth=0.9, zorder=2)
    ax2.set_xticks(range(len(PIDS)))
    ax2.set_xticklabels(PIDS, fontsize=10)
    ax2.set_ylabel(r"$\Delta$SRR difference", fontsize=11)
    ax2.set_title("(b) The same difference per persona, with the spread across runs",
                  fontweight="bold", fontsize=11.5)
    ax2.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax2.legend(fontsize=9.5, frameon=True, framealpha=0.95, loc="best")

    fig.tight_layout(pad=0.6)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print(f"wrote {OUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
