#!/usr/bin/env python3
"""Fig. A.1: Quantitative A3 (Verbatim Grounding) vs. A7 (Coverage) Trade-off & Token Contraction under OntoRL."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("VERIWIKI_ASSETS_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
OUT_FINAL = ROOT / "figures_final"
OUT_MS = ROOT / "manuscript" / "figs"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.6,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_A3 = "#1E4E8C"       # Hero blue for A3 grounding
C_A7 = "#D97706"       # Warm amber for A7 coverage
C_FIXED = "#0F766E"    # Teal for Fixed GRPO
C_TOK_FILL = "#E2E8F0"
C_TEXT = "#0F172A"
C_GRID = "#E2E8F0"


def style_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def smooth(y: np.ndarray, k: int = 3) -> np.ndarray:
    if len(y) < k:
        return y
    kernel = np.ones(k) / k
    padded = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main():
    tc = json.loads((DATA_DIR / "training_curves.json").read_text(encoding="utf-8"))
    ws = [
        json.loads(line)
        for line in (DATA_DIR / "weights.history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    o_steps = np.array([r["step_bin"] + 5 for r in tc["ontorl"]])
    o_a3 = np.array([r["caps_mean"]["A3-grounding"] for r in tc["ontorl"]])
    o_a7 = np.array([r["caps_mean"]["A7-coverage"] for r in tc["ontorl"]])
    o_tok = np.array([r["mean_tokens"] for r in tc["ontorl"]]) / 1000.0

    f_steps = np.array([r["step_bin"] + 5 for r in tc["fixed"]])
    f_a3 = np.array([r["caps_mean"]["A3-grounding"] for r in tc["fixed"]])
    f_a7 = np.array([r["caps_mean"]["A7-coverage"] for r in tc["fixed"]])
    f_tok = np.array([r["mean_tokens"] for r in tc["fixed"]]) / 1000.0

    w_steps = np.array([w["step"] for w in ws])
    w_a3 = np.array([w["weights"]["A3-grounding"] for w in ws])
    w_a7 = np.array([w["weights"]["A7-coverage"] for w in ws])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.75), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.935, top=0.86, bottom=0.23, wspace=0.30)

    # ---------------- Panel a: A3 & A7 trajectories ----------------
    style_ax(ax1)
    ax1.axvspan(0, 95, color="#FEF3C7", alpha=0.28, zorder=0)
    ax1.axvspan(95, 305, color="#EFF6FF", alpha=0.36, zorder=0)
    ax1.axvline(95, color="#94A3B8", linestyle=":", linewidth=0.9, zorder=1)

    ax1.plot(o_steps, o_a3, color=C_A3, linewidth=2.0, marker="o", markersize=2.6,
             label="OntoRL: A3 Grounding", zorder=4)
    ax1.plot(o_steps, o_a7, color=C_A7, linewidth=1.85, marker="s", markersize=2.4,
             label="OntoRL: A7 Coverage", zorder=4)
    ax1.plot(f_steps, f_a3, color=C_A3, linewidth=1.2, linestyle="--", alpha=0.65,
             label="Fixed GRPO: A3 Grounding", zorder=3)
    ax1.plot(f_steps, f_a7, color=C_FIXED, linewidth=1.2, linestyle="--", alpha=0.72,
             label="Fixed GRPO: A7 Coverage", zorder=3)

    ax1.text(47, 1.008, "Phase 1: Pruning\nverbosity", ha="center", va="top",
             fontsize=6.5, color="#92400E", fontweight="bold")
    ax1.text(200, 1.008, "Phase 2: Equilibrium (high A3,\nstabilized A7 floor)", ha="center", va="top",
             fontsize=6.5, color=C_A3, fontweight="bold")

    ax1.annotate("A7 dip (0.74)\ntriggers $w_{A_7}\\uparrow$", xy=(45, 0.742), xytext=(62, 0.703),
                 fontsize=6.4, color="#92400E",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#FDE68A", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.85))
    ax1.annotate("A3 reaches 0.90–0.93\n(vs. Fixed 0.82–0.85)", xy=(245, 0.933), xytext=(155, 0.725),
                 fontsize=6.4, color=C_A3,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#BFDBFE", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_A3, lw=0.85))

    ax1.set_xlim(0, 305)
    ax1.set_ylim(0.68, 1.02)
    ax1.set_xlabel("RL optimization step")
    ax1.set_ylabel("Mean rollout capability score")
    ax1.set_title("a  Grounding (A3) vs. coverage (A7) trajectories", loc="left", pad=8, color=C_TEXT)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=True,
               facecolor="white", edgecolor="#CBD5E1", ncol=2, columnspacing=1.0)

    # ---------------- Panel b: Output length & adaptive weights ----------------
    style_ax(ax2)
    ax2.fill_between(o_steps, 2.5, o_tok, color=C_TOK_FILL, alpha=0.62, zorder=1)
    l1, = ax2.plot(o_steps, o_tok, color="#475569", linewidth=1.65, marker="o", markersize=2.1,
                   label="OntoRL mean tokens (k)", zorder=2)
    l2, = ax2.plot(f_steps, f_tok, color="#64748B", linewidth=1.15, linestyle=":",
                   label="Fixed GRPO tokens (k)", zorder=2)

    ax2.set_xlim(0, 305)
    ax2.set_ylim(2.5, 8.2)
    ax2.set_xlabel("RL optimization step")
    ax2.set_ylabel("Mean rollout length (×1,000 tokens)", color="#334155")
    ax2.tick_params(axis="y", colors="#334155")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["left"].set_visible(False)
    ax2_r.spines["right"].set_color(C_A7)

    # Show subtle raw trace + 3-point smoothed trend for visual clarity
    ax2_r.plot(w_steps, w_a7, color=C_A7, linewidth=0.75, alpha=0.30, zorder=3)
    ax2_r.plot(w_steps, w_a3, color=C_A3, linewidth=0.75, alpha=0.28, zorder=3)
    l3, = ax2_r.plot(w_steps, smooth(w_a7, 3), color=C_A7, linewidth=2.1,
                     label="Adaptive weight $w_{A_7}(t)$ (3-pt avg)", zorder=4)
    l4, = ax2_r.plot(w_steps, smooth(w_a3, 3), color=C_A3, linewidth=1.65, linestyle="--",
                     label="Adaptive weight $w_{A_3}(t)$ (3-pt avg)", zorder=4)
    ax2_r.axhline(0.15, color=C_A7, linestyle=":", linewidth=0.85, alpha=0.6)
    ax2_r.text(8, 0.153, "Fixed $w_{A_7}=0.15$", ha="left", va="bottom", fontsize=6.1,
               color="#B45309", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.82))

    ax2_r.set_ylim(0.05, 0.305)
    ax2_r.set_ylabel("Adaptive capability weight $w_k(t)$", color="#92400E")
    ax2_r.tick_params(axis="y", colors="#92400E")

    ax2.annotate("−43% length\n(7.3k → 4.2k)", xy=(85, 4.195), xytext=(18, 2.85),
                 fontsize=6.4, color="#334155", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85))
    ax2_r.annotate("$w_{A_7}$ rises 0.07 → 0.27\nto counter coverage drop", xy=(250, 0.252), xytext=(110, 0.272),
                   fontsize=6.4, color="#92400E", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#FDE68A", lw=0.6),
                   arrowprops=dict(arrowstyle="->", color=C_A7, lw=0.85))

    ax2.set_title("b  Token contraction and counter-balancing $w_{A_7}(t)$", loc="left", pad=8, color=C_TEXT)
    lines = [l1, l2, l3, l4]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=True,
               facecolor="white", edgecolor="#CBD5E1", ncol=2, columnspacing=0.9, fontsize=6.3)

    for out_dir in (OUT_FINAL, OUT_MS):
        out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FINAL / "FigA1_A3_A7_Tradeoff.pdf", bbox_inches="tight")
    fig.savefig(OUT_FINAL / "FigA1_A3_A7_Tradeoff.svg", bbox_inches="tight")
    fig.savefig(OUT_FINAL / "FigA1_A3_A7_Tradeoff.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_MS / "FigA1_A3_A7_Tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Regenerated FigA1_A3_A7_Tradeoff.{pdf,svg,png}")


if __name__ == "__main__":
    main()
