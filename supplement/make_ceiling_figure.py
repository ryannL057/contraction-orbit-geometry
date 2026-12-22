#!/usr/bin/env python3
"""Render the (q, angle) map of how much direction can ever be worth.

Panel (a) draws ceiling(q, c) = (q/(1-q)) / sup_k b_k(q, c) from
`artifacts/directional_ceiling.csv`, produced by `directional_ceiling.py`.
Because every b_k is attained, the ceiling bounds the gain of any all-future
directional law whether or not rotations are extremal. Panel (b) draws the
horizon at which the attained rotation family peaks. Nothing is computed
here beyond reading the CSV; the audited numbers live in the JSON record.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathematics-mpl")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1788134400")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter

from figure_hygiene import strip_svg_provenance

HERE = Path(__file__).resolve().parent
INK = "#333333"
GREY = "#8C8C8C"
NETWORK_Q = 0.902921159332
NETWORK_C = 0.09            # angle used in the Discussion's 1.93 ceiling
NETWORK_MAX_COS = 0.6031    # largest recorded cosine, body_limits.tex
Q_DAGGER = 0.85316953


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader((HERE / "artifacts/directional_ceiling.csv").open()))
    qs = sorted({float(r["q"]) for r in rows})
    cs = sorted({float(r["c"]) for r in rows})
    ceiling = np.full((len(cs), len(qs)), np.nan)
    horizon = np.full((len(cs), len(qs)), np.nan)
    for r in rows:
        i, j = cs.index(float(r["c"])), qs.index(float(r["q"]))
        ceiling[i, j] = float(r["ceiling"])
        horizon[i, j] = float(r["worst_rotation_horizon"])
    if np.isnan(ceiling).any() or np.isnan(horizon).any():
        raise AssertionError("directional_ceiling.csv does not fill the grid")
    return np.array(qs), np.array(cs), ceiling, horizon


def main() -> None:
    qs, cs, ceiling, horizon = load()
    angles = np.degrees(np.arccos(cs))
    # Cell edges for pcolormesh: uniform in q, nonuniform in angle.
    q_edges = np.concatenate([[qs[0] - 0.005], (qs[:-1] + qs[1:]) / 2, [qs[-1] + 0.005]])
    a_sorted = np.sort(angles)
    a_edges = np.concatenate([[0.0], (a_sorted[:-1] + a_sorted[1:]) / 2, [90.0]])
    order = np.argsort(angles)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "mathematics-directional-ceiling-v1",
        "savefig.facecolor": "white",
    })
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(5.50, 2.75),
        gridspec_kw={"left": 0.085, "right": 0.955, "bottom": 0.175, "top": 0.885,
                     "wspace": 0.46},
    )

    order_field = {"ceiling": ceiling[order, :], "horizon": horizon[order, :]}
    cmesh = left.pcolormesh(q_edges, a_edges, order_field["ceiling"], cmap="Blues",
                            norm=LogNorm(vmin=1.3, vmax=60.0), rasterized=True,
                            linewidth=0)
    contours = left.contour(qs, a_sorted, order_field["ceiling"],
                            levels=(1.5, 2, 3, 5, 10, 20), colors=INK, linewidths=0.6)
    left.clabel(contours, fmt="%g×", fontsize=6.5, inline=True, inline_spacing=2)
    cbar = fig.colorbar(cmesh, ax=left, pad=0.02, fraction=0.05, aspect=28,
                        ticks=FixedLocator([1.5, 2, 3, 5, 10, 20, 50]))
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g×" % v))
    cbar.ax.yaxis.set_minor_locator(FixedLocator([]))
    left.set_title("(a) Ceiling on any directional gain", loc="left", pad=5)

    bounds = [1, 2, 3, 5, 10, 20, 50, 100, 300]
    hmesh = right.pcolormesh(q_edges, a_edges, order_field["horizon"], cmap="Oranges",
                             norm=BoundaryNorm(bounds, 256), rasterized=True,
                             linewidth=0)
    hbar = fig.colorbar(hmesh, ax=right, pad=0.02, fraction=0.05, aspect=28,
                        ticks=FixedLocator(bounds), spacing="uniform")
    hbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%d" % v))
    right.set_title("(b) Worst step among attained traces", loc="left", pad=5)

    for axis, bar in ((left, cbar), (right, hbar)):
        bar.ax.tick_params(length=2, width=0.6, labelsize=7)
        bar.outline.set_linewidth(0.5)
        axis.set(xlim=(q_edges[0], q_edges[-1]), ylim=(0, 90),
                 xlabel="Contraction bound $q$")
        axis.set_xticks([0.2, 0.5, 0.8, 1.0], labels=["0.2", "0.5", "0.8", "1"])
        axis.set_yticks([0, 30, 60, 90])
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, width=0.7, labelsize=8)
        # The recorded network: the angle used for the 1.93 ceiling, and the
        # bracket of angles its recorded decision normals actually occupy.
        top, bottom = 90.0, math.degrees(math.acos(NETWORK_MAX_COS))
        axis.plot([NETWORK_Q, NETWORK_Q], [bottom, top], color=INK, linewidth=1.2,
                  solid_capstyle="butt", zorder=5, clip_on=False)
        for y in (bottom, top):
            axis.plot([NETWORK_Q - 0.012, NETWORK_Q + 0.012], [y, y], color=INK,
                      linewidth=1.0, zorder=5, clip_on=False)
        axis.scatter([NETWORK_Q], [math.degrees(math.acos(NETWORK_C))], marker="o",
                     s=16, color="white", edgecolor=INK, linewidth=0.9, zorder=6)
        axis.axvline(Q_DAGGER, color=GREY, linewidth=0.6, linestyle=(0, (2.5, 1.5)),
                     zorder=4)
        axis.annotate("$q_\\dagger$", (Q_DAGGER, 89.0), xytext=(-3, 0),
                      textcoords="offset points", fontsize=7.0, ha="right", va="top",
                      color=GREY)
    left.set_ylabel("Angle to observed step (degrees)")
    left.annotate("recorded\nnormals", (NETWORK_Q, 66.0), xytext=(-8, 0),
                  textcoords="offset points", fontsize=6.8, ha="right", va="center",
                  color=INK)
    left.annotate("1.93×", (NETWORK_Q, math.degrees(math.acos(NETWORK_C))),
                  xytext=(-9, -9), textcoords="offset points", fontsize=6.8,
                  ha="right", va="top", color=INK)
    right.text(0.10, 20.0, "first step\nis worst", fontsize=6.8, color=INK,
               ha="left", va="center")
    right.annotate("step 23", (NETWORK_Q, math.degrees(math.acos(NETWORK_C))),
                   xytext=(-9, -9), textcoords="offset points", fontsize=6.8,
                   ha="right", va="top", color=INK)

    for folder in (HERE / "figs", HERE / "artifacts"):
        folder.mkdir(exist_ok=True)
    fig.savefig(HERE / "figs/fig_directional_ceiling.pdf", dpi=300)
    fig.savefig(HERE / "artifacts/fig_directional_ceiling.svg")
    fig.savefig(HERE / "artifacts/fig_directional_ceiling.png", dpi=300)
    plt.close(fig)
    strip_svg_provenance(HERE / "artifacts/fig_directional_ceiling.svg")
    print("Ceiling figure generated from %d x %d grid cells." % ceiling.shape)


if __name__ == "__main__":
    main()
