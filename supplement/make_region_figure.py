#!/usr/bin/env python3
"""Render the (q, c) map of what the directional theorems prove.

The figure separates three statuses that the scope table states in words:

*   an exact threshold, where the displayed boundary is both necessary and
    sufficient (the second-step curve Q_2 of `thm:threshold-curve`, the
    aligned constant q_dagger of `thm:all-future-backward`, and the
    necessary screen q <= c of `prop:angular-admissibility`);
*   a proved range, which the theorems cover but are not claimed to
    exhaust (the all-angle factor bands of `thm:angular-finite`, the
    rectangle of `thm:threshold-curve`, the region of `thm:angular-future`);
*   the remaining parameters, where these theorems say nothing.

Curve coordinates come from the exact rational parameterization in
`phase_boundary.curve_point`; every sampled point is checked to satisfy
b_2 = q and c_2(t) = c in exact arithmetic before it is drawn. Plotting is
floating point and illustrative. No bound, region or threshold originates
here: each is already stated in the manuscript.
"""

from __future__ import annotations

import csv
import math
import os
from fractions import Fraction as R
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathematics-mpl")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1788134400")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from figure_hygiene import strip_svg_provenance
from phase_boundary import angle_two, curve_point, support_two

HERE = Path(__file__).resolve().parent
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#00866A"
INK = "#333333"
GREY = "#8C8C8C"

# Constants the manuscript states; all are re-checked below.
Q_DAGGER = 0.85316953            # thm:all-future-backward, aligned direction
Q_TWO_LIMIT = (2 + math.sqrt(2)) / 4   # sup of the second-step curve at c -> 1
CURVE_FACTOR_CAP = R(1067, 1250)  # upper factor corner of thm:threshold-curve
LOWER_CORNER = (R(1, 2), R(22, 27))   # lower corner of the same range
ANGULAR_REGION_Q = (R(4, 5), R(83, 100))       # eq:angular-region
ANGULAR_REGION_C = (R(199, 200), R(1))
# ex:reflection-nonrotation and ex:five-step-nonrotation. Both lie outside the
# factor bands drawn in panel (a), which is the point of marking them.
EXAMPLES = ((R(2, 5), R(9, 10), "Reflection"),
            (R(55, 100), R(7, 10), "Fifth iterate"))
BAND_EDGES = (R(1, 2), R(4, 5))   # all-angle supports at k = 2 and k = 3
ZOOM_Q = (0.45, 0.905)
ZOOM_ANGLE = (0.0, 44.0)


def degrees(cosine) -> float:
    return math.degrees(math.acos(float(cosine)))


# Rational parameter interval: m = 1/6 gives the corner q = 1/2, c = 22/27, and
# M_HIGH is a rational just below (sqrt2 - 1)/2, where the curve reaches c = 1.
M_LOW = R(1, 6)
M_HIGH = R(20710678118, 10 ** 11)


def exact_curve(samples: int = 220):
    """Sample the threshold curve, verifying each point in exact arithmetic."""
    if not float(M_HIGH) < (math.sqrt(2) - 1) / 2:
        raise AssertionError("parameter cap is not below the curve's endpoint")
    rows = []
    for index in range(samples + 1):
        # Rational parameters, so every sampled point is an exact curve point.
        m = M_LOW + R(index, samples) * (M_HIGH - M_LOW)
        q, t, c = curve_point(m)
        if support_two(q, t) != q or angle_two(q, t) != c:
            raise AssertionError("sampled point is not on the exact curve")
        if not 0 < c <= 1:
            raise AssertionError("sampled direction left the admissible range")
        rows.append((m, q, c))
    return rows


def main() -> None:
    rows = exact_curve()

    # Anchors stated in the manuscript, verified before anything is drawn.
    q_low, t_low, c_low = curve_point(R(1, 6))
    if (q_low, c_low) != LOWER_CORNER or support_two(q_low, t_low) != q_low:
        raise AssertionError("the lower corner q = 1/2, c = 22/27 is not exact")
    if not CURVE_FACTOR_CAP > Q_TWO_LIMIT > Q_DAGGER:
        raise AssertionError("factor cap no longer covers the curve's supremum")
    if abs(degrees(LOWER_CORNER[1]) - 35.431) > 5e-4:
        raise AssertionError("widest covered angle is not 35.431 degrees")
    if abs(degrees(ANGULAR_REGION_C[0]) - 5.732) > 5e-4:
        raise AssertionError("near-alignment edge is not 5.732 degrees")
    for (_, cosine, label), expected in zip(EXAMPLES, (25.842, 45.573)):
        if abs(degrees(cosine) - expected) > 5e-4:
            raise AssertionError(f"{label} direction is not {expected} degrees")
    if any(q >= BAND_EDGES[1] for q, _, _ in EXAMPLES):
        raise AssertionError("a marked counterexample sits inside the step-3 band")
    curve_q = np.array([float(q) for _, q, _ in rows])
    curve_angle = np.array([degrees(c) for _, _, c in rows])
    if not np.all(np.diff(curve_q) > 0) or not np.all(np.diff(curve_angle) < 0):
        raise AssertionError("curve samples are not monotone in q and angle")
    if curve_q.max() >= Q_TWO_LIMIT or curve_angle.max() > degrees(LOWER_CORNER[1]) + 1e-9:
        raise AssertionError("curve samples leave the proved rectangle")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.0,
        "legend.fontsize": 7.0,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "mathematics-proved-regions-v1",
        "savefig.facecolor": "white",
    })
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(5.00, 2.70),
        gridspec_kw={"width_ratios": (1.0, 1.10), "left": 0.085, "right": 0.988,
                     "bottom": 0.285, "top": 0.885, "wspace": 0.28},
    )

    # ---------------- panel (a): the whole plane ----------------
    # The two factor bands are nested, so the outer one is drawn first and the
    # inner one deepens it; the labels below say which horizon each admits.
    left.set_title("(a) Exact supports at every angle", loc="left", pad=5)
    left.add_patch(Rectangle((float(BAND_EDGES[0]), 0.0), 1 - float(BAND_EDGES[0]),
                             180.0, facecolor=BLUE, alpha=0.10, linewidth=0))
    left.add_patch(Rectangle((float(BAND_EDGES[1]), 0.0), 1 - float(BAND_EDGES[1]),
                             180.0, facecolor=BLUE, alpha=0.16, linewidth=0))
    # Horizontal leaders keep the band labels off the lines they name; the
    # earlier rotated labels sat on the lines and were crossed by the screen.
    for edge, height, label in (
        (BAND_EDGES[0], 170.0, "$q\\geq1/2$: step 2 exact"),
        (BAND_EDGES[1], 148.0, "$q\\geq4/5$: also step 3"),
    ):
        left.axvline(float(edge), color=BLUE, linewidth=0.9)
        left.annotate(label, (float(edge), height), xytext=(0.035, height),
                      textcoords="data", color=BLUE, fontsize=6.5,
                      va="center", ha="left",
                      arrowprops={"arrowstyle": "->", "color": BLUE,
                                  "linewidth": 0.6, "shrinkA": 3, "shrinkB": 0})
    grid_q = np.linspace(0.001, 1.0, 800)
    left.plot(grid_q, np.degrees(np.arccos(grid_q)), color=GREEN, linewidth=1.4,
              zorder=3)
    # The same second-step curve panel (b) magnifies, so the black legend entry
    # and the zoom box both have a referent in this panel.
    left.plot(curve_q, curve_angle, color=INK, linewidth=1.1, zorder=4)
    left.plot([0.0, 1.0], [0.0, 0.0], color=ORANGE, linewidth=2.6,
              solid_capstyle="butt", zorder=5)
    left.text(0.035, 7.0, "Theorems 1 and 3", color=ORANGE,
              fontsize=6.5, va="bottom")
    for example_q, example_c, label in EXAMPLES:
        left.scatter([float(example_q)], [degrees(example_c)], marker="D", s=18,
                     color=INK, zorder=7)
        left.annotate(label, (float(example_q), degrees(example_c)),
                      xytext=(-13, 0), textcoords="offset points", fontsize=6.5,
                      va="center", ha="right", zorder=7)
    left.add_patch(Rectangle((ZOOM_Q[0], ZOOM_ANGLE[0]), ZOOM_Q[1] - ZOOM_Q[0],
                             ZOOM_ANGLE[1] - ZOOM_ANGLE[0], facecolor="none",
                             edgecolor=GREY, linewidth=0.6,
                             linestyle=(0, (2.5, 1.5)), zorder=6))
    left.annotate("(b)", (ZOOM_Q[1], ZOOM_ANGLE[1]), xytext=(2, 1),
                  textcoords="offset points", color=GREY, fontsize=6.5)
    left.set(xlim=(0, 1), ylim=(-4, 182), xlabel="Contraction bound $q$",
             ylabel="Angle to observed step (degrees)")
    left.set_xticks([0, 0.5, 0.8, 1])
    left.set_yticks([0, 45, 90, 135, 180])

    # ---------------- panel (b): near alignment ----------------
    right.set_title("(b) All-future threshold near alignment", loc="left", pad=5)
    rect_q0, rect_q1 = float(LOWER_CORNER[0]), float(CURVE_FACTOR_CAP)
    right.add_patch(Rectangle((rect_q0, 0.0), rect_q1 - rect_q0,
                              degrees(LOWER_CORNER[1]), facecolor=BLUE,
                              alpha=0.13, linewidth=0, zorder=1))
    right.add_patch(Rectangle((rect_q0, 0.0), rect_q1 - rect_q0,
                              degrees(LOWER_CORNER[1]), facecolor="none",
                              edgecolor=BLUE, linewidth=0.8, zorder=2))
    right.add_patch(Rectangle(
        (float(ANGULAR_REGION_Q[0]), 0.0),
        float(ANGULAR_REGION_Q[1] - ANGULAR_REGION_Q[0]),
        degrees(ANGULAR_REGION_C[0]), facecolor="none", edgecolor=ORANGE,
        hatch="////", linewidth=0.8, zorder=3))
    right.annotate("Theorem 5", (float(ANGULAR_REGION_Q[0]), 2.9),
                   xytext=(-46, 10), textcoords="offset points", color=ORANGE,
                   fontsize=6.5, va="center",
                   arrowprops={"arrowstyle": "->", "color": ORANGE,
                               "linewidth": 0.6, "shrinkA": 1, "shrinkB": 2})
    right.plot(curve_q, curve_angle, color=INK, linewidth=1.6, zorder=5)
    right.plot(np.linspace(ZOOM_Q[0], ZOOM_Q[1], 400),
               np.degrees(np.arccos(np.linspace(ZOOM_Q[0], ZOOM_Q[1], 400))),
               color=GREEN, linewidth=1.4, zorder=4)
    # The screen only clips the top right corner here, so it is named in place
    # rather than left for the reader to match against the legend.
    right.annotate("necessary screen $q\\leq c$", (0.762, 40.3),
                   xytext=(0.455, 41.2), textcoords="data", color=GREEN,
                   fontsize=6.5, ha="left", va="center",
                   arrowprops={"arrowstyle": "->", "color": GREEN,
                               "linewidth": 0.6, "shrinkA": 3, "shrinkB": 1})
    right.scatter([Q_DAGGER], [0.0], marker="o", s=20, color=INK, zorder=6,
                  clip_on=False)
    # Placed to the right: the curve arrives from the upper left, and the tick
    # at 0.854 below is the rectangle's edge, not this constant.
    right.annotate("$q_\\dagger$", (Q_DAGGER, 0.0), xytext=(6, 1),
                   textcoords="offset points", fontsize=7.0, ha="left",
                   va="center")
    right.text(0.505, 12.5, "first step bounds\nevery later time", color=INK,
               fontsize=6.5, ha="left", va="center")
    right.text(0.615, 31.0, "a transient exceeds $qd$", color=INK,
               fontsize=6.5, ha="left", va="center")
    right.set(xlim=ZOOM_Q, ylim=(-1.2, ZOOM_ANGLE[1]),
              xlabel="Contraction bound $q$",
              ylabel="Angle to observed step (degrees)")
    right.set_xticks([0.5, 0.6, 0.7, 0.8, rect_q1],
                     labels=["0.5", "0.6", "0.7", "0.8", "0.854"])
    right.set_yticks([0, 10, 20, 30, degrees(LOWER_CORNER[1])],
                     labels=["0", "10", "20", "30", "35.4"])

    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, width=0.7, labelsize=7.5)

    # One legend for both panels: inside panel (a) it advertised the black
    # threshold and the hatched region, neither of which panel (a) carried.
    handles = [
        Line2D([], [], color=INK, linewidth=1.6, label="exact threshold"),
        Line2D([], [], color=GREEN, linewidth=1.4, label="necessary screen $q\\leq c$"),
        Patch(facecolor=BLUE, alpha=0.15, edgecolor=BLUE, linewidth=0.8,
              label="proved range, not maximal"),
        Line2D([], [], color=ORANGE, linewidth=2.6,
               label="aligned direction $c=1$"),
        Patch(facecolor="none", edgecolor=ORANGE, hatch="////", linewidth=0.8,
              label="exact all-future support"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               handlelength=1.6, borderpad=0, labelspacing=0.3,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.005))

    for folder in (HERE / "figs", HERE / "artifacts"):
        folder.mkdir(exist_ok=True)
    fig.savefig(HERE / "figs/fig_proved_regions.pdf")
    fig.savefig(HERE / "artifacts/fig_proved_regions.svg")
    fig.savefig(HERE / "artifacts/fig_proved_regions.png", dpi=300)
    plt.close(fig)
    strip_svg_provenance(HERE / "artifacts/fig_proved_regions.svg")

    with (HERE / "artifacts/proved_regions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["m", "q_exact", "c_exact", "q", "angle_degrees"])
        for m, q, c in rows:
            writer.writerow([str(m), str(q), str(c), float(q), degrees(c)])
    print("Region figure generated; exact curve and corner checks passed "
          f"({len(rows)} verified curve points).")


if __name__ == "__main__":
    main()
