#!/usr/bin/env python3
"""Fig. 6: Blind Domain-Expert Evaluation + Ontological Type Diversity of VeriWiki Stores."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("VERIWIKI_ASSETS_ROOT", Path(__file__).resolve().parents[1]))
OUT_FINAL = ROOT / "figures_final"
OUT_MS = ROOT / "manuscript" / "figs"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.72,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_SFT = "#94A3B8"
C_FIXED = "#0F766E"
C_ONTO = "#1E4E8C"
C_TEACH = "#D97706"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"

# Panel (a): blind expert scores (mean of 2 raters, n = 40 units per system)
SYSTEMS = ["SFT\n(Qwen3-8B)", "Fixed-Weight\nGRPO (160)", "Qwen3-8B-\nOntoRL", "DeepSeek\n(single-pass)"]
COLORS = [C_SFT, C_FIXED, C_ONTO, C_TEACH]

# Panel (b): ontological type distribution of full held-out stores
TYPE_ORDER = ["Fact", "Principle", "Formula", "Quantity", "ProcessConcept",
              "Concept", "Procedure", "MaterialConcept", "Misconception", "WorkedExample"]
TYPE_LABELS = ["Fact", "Principle", "Formula", "Quantity", "Process Concept",
               "Concept", "Procedure", "Material Concept", "Misconception", "Worked Example"]
TYPE_COUNTS = {
    "SFT\n(Qwen3-8B)": {"Fact": 1184, "Principle": 564, "Formula": 250, "Quantity": 150, "ProcessConcept": 138,
                       "Concept": 137, "Procedure": 45, "MaterialConcept": 38, "Misconception": 17, "WorkedExample": 10},
    "Fixed-Weight\nGRPO (160)": {"Fact": 2269, "Formula": 99, "ProcessConcept": 58, "Quantity": 58,
                                 "Concept": 49, "Principle": 30, "Procedure": 12, "WorkedExample": 12,
                                 "MaterialConcept": 9, "Misconception": 0},
    "Qwen3-8B-\nOntoRL": {"Principle": 1062, "Fact": 753, "Formula": 222, "Quantity": 170,
                          "ProcessConcept": 158, "Concept": 76, "Procedure": 74, "MaterialConcept": 57,
                          "Misconception": 24, "WorkedExample": 14},
    "DeepSeek\n(single-pass)": {"Fact": 938, "Principle": 639, "Formula": 308, "Quantity": 200, "Concept": 170,
                           "ProcessConcept": 139, "Procedure": 66, "Misconception": 54,
                           "MaterialConcept": 37, "WorkedExample": 14},
}
TYPE_COLORS = ["#CBD5E1", "#1E4E8C", "#D97706", "#0F766E", "#7C3AED",
               "#64748B", "#DC2626", "#059669", "#EA580C", "#9333EA"]

MEANS = np.array([
    [4.60, 3.91, 4.36, 3.81],   # SFT
    [4.55, 3.70, 4.36, 3.71],   # Fixed
    [4.64, 3.84, 4.04, 3.73],   # OntoRL
    [4.72, 4.15, 4.47, 4.10],   # DeepSeek
])
SDS = np.array([
    [0.73, 0.66, 0.91, 0.66],
    [0.81, 0.67, 0.90, 0.69],
    [0.61, 0.79, 1.00, 0.72],
    [0.44, 0.51, 0.80, 0.52],
])
DIMS = ["Scientific\naccuracy", "Pedagogical\nutility", "Structure &\ntraceability", "Overall\nquality"]


def style_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85), dpi=300)
    fig.subplots_adjust(left=0.062, right=0.985, top=0.86, bottom=0.30, wspace=0.24)

    # ---------------- Panel a: grouped bars with error bars ----------------
    style_ax(ax1)
    x = np.arange(len(DIMS))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for i, (name, col, off) in enumerate(zip(SYSTEMS, COLORS, offsets)):
        bars = ax1.bar(x + off, MEANS[i], width * 0.92, yerr=SDS[i], capsize=1.9,
                       color=col, edgecolor="white", linewidth=0.5, label=name.replace("\n", " "),
                       error_kw=dict(elinewidth=0.7, ecolor="#475569"), zorder=3)
        for j, bar in enumerate(bars):
            ax1.text(bar.get_x() + bar.get_width() / 2, MEANS[i][j] + SDS[i][j] + 0.08,
                     f"{MEANS[i][j]:.2f}", ha="center", va="bottom", fontsize=5.2,
                     color="#334155", rotation=90)

    ax1.axhline(4.0, color="#B45309", linestyle=":", linewidth=0.9, zorder=2)
    ax1.text(3.74, 4.0, "4.0\nref.", ha="right", va="center", fontsize=5.5, color="#B45309",
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
    ax1.set_xticks(x)
    ax1.set_xticklabels(DIMS)
    ax1.set_xlim(-0.52, 3.78)
    ax1.set_ylim(3.0, 5.75)
    ax1.set_ylabel("Blind expert rating (1–5)")
    ax1.set_title("a  Blind domain-expert ratings (2 raters, n = 40 units each)", loc="left", pad=8, color=C_TEXT)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=True, facecolor="white",
               edgecolor="#CBD5E1", ncol=2, columnspacing=1.0)

    # ---------------- Panel b: stacked type distribution ----------------
    style_ax(ax2, grid_axis=None)
    y = np.arange(len(SYSTEMS))
    left = np.zeros(len(SYSTEMS))
    for k, (tkey, tlabel, tcol) in enumerate(zip(TYPE_ORDER, TYPE_LABELS, TYPE_COLORS)):
        vals = np.array([TYPE_COUNTS[s].get(tkey, 0) for s in SYSTEMS], dtype=float)
        tots = np.array([sum(TYPE_COUNTS[s].values()) for s in SYSTEMS], dtype=float)
        share = vals / tots * 100.0
        ax2.barh(y, share, left=left, height=0.60, color=tcol, edgecolor="white",
                 linewidth=0.45, label=tlabel, zorder=3)
        for i in range(len(SYSTEMS)):
            if share[i] > 6.5:
                ax2.text(left[i] + share[i] / 2, y[i], f"{share[i]:.0f}%", ha="center", va="center",
                         fontsize=5.6, color="white" if tcol in ("#1E4E8C", "#0F766E", "#D97706",
                                                                "#7C3AED", "#DC2626", "#059669",
                                                                "#EA580C", "#9333EA") else "#334155",
                         fontweight="bold")
        left += share

    eff_types = ["4.91", "1.84", "5.16", "5.87"]
    for i, s in enumerate(SYSTEMS):
        ax2.text(101.5, y[i], f"{eff_types[i]} eff. types", ha="left", va="center",
                 fontsize=5.9, color="#334155", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(SYSTEMS)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of knowledge units in held-out store (%)")
    ax2.set_title("b  Ontological type diversity (full mech_shu stores)", loc="left", pad=8, color=C_TEXT)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=True, facecolor="white",
               edgecolor="#CBD5E1", ncol=5, columnspacing=0.7, handlelength=1.0, handletextpad=0.4,
               fontsize=5.7)

    for out_dir in (OUT_FINAL, OUT_MS):
        out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FINAL / "Fig6_Blind_Eval_Type_Diversity.pdf", bbox_inches="tight")
    fig.savefig(OUT_FINAL / "Fig6_Blind_Eval_Type_Diversity.svg", bbox_inches="tight")
    fig.savefig(OUT_FINAL / "Fig6_Blind_Eval_Type_Diversity.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_MS / "Fig6_Blind_Eval_Type_Diversity.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig6_Blind_Eval_Type_Diversity.{pdf,svg,png}")


if __name__ == "__main__":
    main()
