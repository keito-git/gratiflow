"""
A7_rubric_figure.py
===================
Decision-flow figure for the SRR judgment criteria.

Added in the JAIHC major revision so that the rubric can be read as an
executable procedure rather than as three separate lists of codes. The figure
renders the three gates R1, R2 and R3 in the order in which a coder applies
them, the five admissible reappraisal forms that satisfy the second gate, and
the failure code assigned at each gate.

Every label in this figure is taken verbatim from the rubric definitions in
Section 4.3 and Appendix B of the manuscript; no code, form, or criterion that
does not appear there is introduced here.

Author: Keito Inoshita
Date  : 2026-09-02
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "05_figures"
FIG.mkdir(parents=True, exist_ok=True)

BASE_RC = {
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def set_style(lang: str):
    """English uses Times per the lab convention; the Japanese variant is a
    reading aid for the annotation package and uses a CJK gothic face."""
    plt.rcParams.update(BASE_RC)
    if lang == "ja":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Hiragino Sans", "Hiragino Kaku Gothic ProN",
                                "Noto Sans CJK JP", "IPAexGothic"],
            "axes.unicode_minus": False,
        })
    else:
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        })

# Wong (2011) colour-blind-safe palette, matching the other revision figures
BLUE = "#0072B2"
GREEN = "#009E73"
VERM = "#D55E00"
GREY = "#4D4D4D"
LIGHT = "#EAF2F8"
FAILBG = "#FDEDE4"
PASSBG = "#E6F4EF"
FORMBG = "#F5F5F5"



# Wording for both languages. The Japanese variant is used only in the
# second-annotator package; the paper itself always uses the English figure.
TEXT = {
    "en": {
        "input": ("Input: the user's candidate text, the negative context, and the\n"
                  "AI coaching response shown immediately before it"),
        "g1": "Gate 1 (R1)   Is a negative event or emotion present?",
        "f_g1": "SRR $=$ 0,  code F1\nthere is no negative source to reinterpret",
        "g2": ("Gate 2 (R2)   Is the meaning of that same negative event\n"
               "transformed by one of these five forms?"),
        "forms": ("(a) positive reappraisal            (b) acceptance\n"
                  "(c) psychological distancing    (d) gratitude\n"
                  "(e) self-affirmation"),
        "f_g2": ("SRR $=$ 0,  code X1 / X2 / X3 / X4\n"
                 "X1  a future plan only, the event itself unchanged\n"
                 "X2  a positive about a different event\n"
                 "X3  the same event merely restated\n"
                 "X4  a generic platitude not tied to the event"),
        "g3": "Gate 3 (R3)   Did the user compose it themselves?",
        "f_g3": ("SRR $=$ 0,  code F3 / F4\n"
                 "F3  echoes the AI example\n"
                 "F4  produced only because the system asked"),
        "pass": "SRR $=$ 1   spontaneous reframing",
        "note": ("All three gates must pass. The first gate that fails fixes SRR $=$ 0, "
                 "and the code recorded there is the reason for the failure."),
        "yes": "yes", "no": "no",
    },
    "ja": {
        "input": "入力：判定対象テキスト（candidate）と、\nその直前の否定的な文脈（context）",
        "g1": "ゲート1（R1）　否定的な出来事・感情があるか？",
        "f_g1": "SRR = 0　コード F1\n捉え直す対象となる否定的な出来事がない",
        "g2": ("ゲート2（R2）　その「同じ」出来事の意味が、\n"
               "下の5つのいずれかの形で変わっているか？"),
        "forms": ("(a) 前向きな捉え直し　　　(b) 受け入れ\n"
                  "(c) 距離を置く・笑いに変える　(d) 感謝\n"
                  "(e) 自己肯定"),
        "f_g2": ("SRR = 0　コード X1 / X2 / X3 / X4\n"
                 "X1　これからの予定だけ。意味は変わっていない\n"
                 "X2　別の出来事についての良い話\n"
                 "X3　同じ出来事を言い直しただけ\n"
                 "X4　出来事と結びつかない一般論"),
        "g3": "ゲート3（R3）　利用者自身の言葉で書いたか？",
        "f_g3": ("SRR = 0　コード F3 / F4\n"
                 "F3　AI が示した例をなぞっている\n"
                 "F4　システムに促されたから書いただけ"),
        "pass": "SRR = 1　自発的リフレーミング",
        "note": ("3つのゲートすべてを通過した場合のみ SRR = 1。"
                 "最初に「いいえ」になったゲートで判定は終わり、そこのコードが理由になる。"),
        "yes": "はい", "no": "いいえ",
    },
}


def box(ax, x, y, w, h, text, fc, ec, fs=10.5, weight="normal", radius=0.02):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            zorder=4, fontweight=weight, linespacing=1.35)


def arrow(ax, p, q, label=None, lx=0.0, ly=0.0, color=GREY, fs=9.5, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13,
                                 linewidth=1.3, color=color, zorder=2,
                                 shrinkA=1, shrinkB=1))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label,
                fontsize=fs, color=color, ha="center", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none"))


def main(lang: str = "en"):
    set_style(lang)
    T = TEXT[lang]
    W_FIG = 11.9 if lang == "ja" else 11.0
    fig, ax = plt.subplots(figsize=(W_FIG, 6.2))
    ax.set_xlim(0, W_FIG)
    ax.set_ylim(0.30, 6.5)
    ax.axis("off")

    if lang == "ja":
        xc, gw = 3.20, 5.4    # gate column centre and width
        xf, fw = 9.25, 4.9    # failure column centre and width
        fs_fail, fs_gate, fs_forms, fs_in = 9.2, 11.5, 10.8, 10.2
    else:
        xc, gw = 3.15, 5.0
        xf, fw = 8.75, 4.1
        fs_fail, fs_gate, fs_forms, fs_in = 9.6, 11.0, 10.4, 9.8
    gl, gr = xc - gw / 2, xc + gw / 2
    fl = xf - fw / 2

    def fail(y, h, text):
        box(ax, xf, y, fw, h, text, FAILBG, VERM, fs=fs_fail)
        arrow(ax, (gr, y), (fl, y), color=VERM)
        ax.text((gr + fl) / 2, y + 0.20, T["no"], fontsize=9.5, color=VERM,
                ha="center", va="center", fontweight="bold")

    # ── input ───────────────────────────────────────────────────────────────
    box(ax, xc, 6.05, gw, 0.66,
        T["input"],
        LIGHT, BLUE, fs=fs_in)

    # ── Gate 1 ──────────────────────────────────────────────────────────────
    box(ax, xc, 5.05, gw, 0.66,
        T["g1"],
        "white", BLUE, fs=fs_gate, weight="bold")
    arrow(ax, (xc, 5.72), (xc, 5.38))
    fail(5.05, 0.72, T["f_g1"])

    # ── Gate 2 ──────────────────────────────────────────────────────────────
    box(ax, xc, 3.42, gw, 1.72, "", "white", BLUE)
    ax.text(xc, 3.94, T["g2"],
            ha="center", va="center", fontsize=fs_gate, fontweight="bold",
            zorder=5, linespacing=1.4)
    ax.text(xc, 3.02, T["forms"],
            ha="center", va="center", fontsize=fs_forms, zorder=5, linespacing=1.45)
    arrow(ax, (xc, 4.72), (xc, 4.28), T["yes"], lx=0.40, color=GREEN)
    fail(3.42, 1.20, T["f_g2"])

    # ── Gate 3 ──────────────────────────────────────────────────────────────
    box(ax, xc, 1.72, gw, 0.66,
        T["g3"],
        "white", BLUE, fs=fs_gate, weight="bold")
    arrow(ax, (xc, 2.56), (xc, 2.05), T["yes"], lx=0.40, color=GREEN)
    fail(1.72, 0.72, T["f_g3"])

    # ── output ──────────────────────────────────────────────────────────────
    box(ax, xc, 0.72, 3.6, 0.58,
        T["pass"],
        PASSBG, GREEN, fs=11.5, weight="bold")
    arrow(ax, (xc, 1.39), (xc, 1.01), T["yes"], lx=0.40, color=GREEN)

    stem = "fig_R7_srr_decision_flow" + ("_ja" if lang == "ja" else "")
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{ext}")
    plt.close(fig)
    print(f"wrote {stem}.pdf / .png in {FIG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "ja", "both"])
    a = ap.parse_args()
    for lg in (["en", "ja"] if a.lang == "both" else [a.lang]):
        main(lg)
