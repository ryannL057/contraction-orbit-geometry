#!/usr/bin/env python3
"""Render the manuscript's existing directional constructions and support laws.

Floating-point plotting is illustrative. The mathematical certificates and the
exact support intervals remain in app_two_step.tex and app_angular.tex.

Panel (a) is drawn to scale, so its two decisive distances are far below one
printed point: the first-future ball clears the boundary by 1/140 and the
second future crosses it by 87/3920, against a ball of radius 25/28. Panel (c)
magnifies the boundary strip so that both signs are visible; its horizontal and
vertical scales differ, and the magnification is stated on the axis.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathematics-mpl")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1788134400")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Rectangle

from figure_hygiene import strip_svg_provenance


HERE = Path(__file__).resolve().parent
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#00866A"
INK = "#333333"

# Window of the magnified boundary strip, in the coordinates of panel (a).
DETAIL_X = (-0.9375, -0.8680)
DETAIL_Y = (-0.1050, 0.6000)
GREY = "#8C8C8C"


def angular_support(q: float, c: np.ndarray, horizon: int) -> np.ndarray:
    """Invert the monotone parameterizations in Appendix A.1 by bisection."""
    Q = q * q
    lower = -0.25 if horizon == 2 else (np.sqrt(9 * Q - 2) - 1) / 6
    lo, hi = np.full_like(c, lower), np.full_like(c, q)
    for _ in range(60):
        t = (lo + hi) / 2
        if horizon == 2:
            W = q * np.sqrt(4 * Q + 4 * t + 1)
            cosine = (2 * Q - 4 * t * t - t) / W
        else:
            W = q * np.sqrt(9 * Q * Q + 12 * Q * t - 2 * Q
                            + 12 * t * t + 4 * t + 1)
            cosine = (-12 * t**3 - 4 * t * t + (9 * Q - 1) * t + 2 * Q) / W
        lo = np.where(cosine > c, t, lo)
        hi = np.where(cosine > c, hi, t)
    t = (lo + hi) / 2
    if horizon == 2:
        return Q * (2 * Q + 3 * t + 1) / (q * np.sqrt(4 * Q + 4 * t + 1))
    return Q * (3 * Q * Q + 5 * Q * t - 2 * Q + 8 * t * t + 3 * t + 1) / (
        q * np.sqrt(9 * Q * Q + 12 * Q * t - 2 * Q + 12 * t * t + 4 * t + 1)
    )


def draw_construction(axis, q, boundary, points, *, detail: bool) -> None:
    """Draw the planar witness; the detail view keeps the same data coordinates."""
    predecessor, current, first, second, fixed = points
    axis.add_patch(Circle((0, 0), q, color=BLUE, alpha=0.08, linewidth=0))
    axis.add_patch(Circle((0, 0), q, facecolor="none", edgecolor=BLUE,
                          linewidth=0.9, zorder=3))
    axis.axvline(boundary, color=ORANGE, linestyle="--", linewidth=0.9, zorder=2)
    if not detail:
        for start, end, color in ((predecessor, current, INK),
                                  (current, first, GREEN), (first, second, GREEN)):
            axis.annotate("", xy=end, xytext=start,
                          arrowprops={"arrowstyle": "->", "color": color,
                                      "linewidth": 1.15, "shrinkA": 3.5,
                                      "shrinkB": 1.5})
        axis.scatter(*predecessor, marker="x", color=INK, s=20, zorder=5)
        axis.scatter([current[0], first[0]], [current[1], first[1]],
                     color=GREEN, s=17, zorder=5)
        axis.scatter(*fixed, marker="*", color=INK, s=38, zorder=6)
    axis.scatter(*second, color=ORANGE, s=20 if not detail else 26, zorder=5)


def main() -> None:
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
        "svg.hashsalt": "mathematics-directional-geometry-v2",
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(5.00, 3.40))
    grid = GridSpec(2, 2, figure=fig, height_ratios=(1.0, 0.42),
                    width_ratios=(1.02, 1.0), left=0.077, right=0.957,
                    bottom=0.090, top=0.878, wspace=0.40, hspace=0.50)
    left = fig.add_subplot(grid[0, 0])
    detail = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[:, 1])

    # Exact rational witness from the two-step theorem, converted only for drawing.
    q = 25 / 28
    boundary = -0.9
    A = np.array([[-1 / 4, -6 / 7], [6 / 7, -1 / 4]])
    predecessor = np.array([-1.0, 0.0])
    current = np.zeros(2)
    first = A @ np.array([1.0, 0.0])
    second = A @ (first + np.array([1.0, 0.0]))
    fixed = np.linalg.solve(np.eye(2) - A, first)
    if not (np.allclose(A.T @ A, q * q * np.eye(2))
            and np.allclose(second, [-723 / 784, 3 / 7])
            and first[0] > -0.9 > second[0] and fixed[0] > -0.9):
        raise AssertionError("planar figure does not reproduce the exact witness")
    # The two distances panel (c) exists to make visible, as exact rationals.
    clearance, crossing = -q - boundary, boundary - second[0]
    if not (np.isclose(clearance, 1 / 140) and np.isclose(crossing, 87 / 3920)):
        raise AssertionError("detail panel mislabels the certified distances")
    points = (predecessor, current, first, second, fixed)

    left.set_title("(a) A later iterate crosses", loc="left", pad=6)
    draw_construction(left, q, boundary, points, detail=False)
    for point, label, offset, kw in (
        (predecessor, "$u$", (-3, -13), {}),
        (current, "$v$", (5, -12), {}),
        (first, "$F(v)$", (6, 2), {}),
        (second, "$F^2(v)$", (-1, 11), {"ha": "center"}),
        (fixed, "$z_F$", (7, -2), {}),
    ):
        left.annotate(label, point, xytext=offset, textcoords="offset points", **kw)
    left.text(0.05, -0.60, "first-future\nball", color=BLUE, ha="center")
    left.text(boundary - 0.055, -0.90, "boundary", rotation=90, color=ORANGE,
              ha="left", va="center", rotation_mode="anchor", fontsize=7.0)
    # Outline of the magnified strip, keyed to panel (c).
    left.add_patch(Rectangle((DETAIL_X[0], DETAIL_Y[0]),
                             DETAIL_X[1] - DETAIL_X[0], DETAIL_Y[1] - DETAIL_Y[0],
                             facecolor="none", edgecolor=GREY, linewidth=0.55,
                             linestyle=(0, (2.5, 1.5)), zorder=1.5))
    left.annotate("(c)", (DETAIL_X[0], 0.22), xytext=(-3, 0),
                  textcoords="offset points", color=GREY, fontsize=7.0,
                  ha="right", va="center")
    left.set(xlim=(-1.10, 1.00), ylim=(-0.98, 1.06), xlabel="$z_1$", ylabel="$z_2$")
    left.set_aspect("equal")
    left.set_xticks([-1, 0, 1])
    left.set_yticks([-0.5, 0, 0.5, 1])

    # Panel (c): same data coordinates, magnified and stretched along z_1 only.
    draw_construction(detail, q, boundary, points, detail=True)
    detail.annotate("$F^2(v)$", second, xytext=(0, -9), textcoords="offset points",
                    ha="center", va="top", color=ORANGE)
    detail.text(-0.8798, -0.052, "ball edge", color=BLUE, ha="center",
                va="center", fontsize=6.5)
    # Label the two certified distances that the main view cannot resolve.
    detail.annotate("", xy=(-q, 0.0), xytext=(boundary, 0.0),
                    arrowprops={"arrowstyle": "<->", "color": INK,
                                "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0})
    detail.text(boundary - 0.0025, 0.0, "clears by 1/140", color=INK, ha="right",
                va="center", fontsize=6.5)
    detail.annotate("", xy=(boundary, second[1]), xytext=(second[0], second[1]),
                    arrowprops={"arrowstyle": "<->", "color": INK,
                                "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0})
    detail.text((second[0] + boundary) / 2, second[1] + 0.048,
                "crosses by 87/3920", color=INK, ha="center", va="bottom",
                fontsize=6.5, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    detail.set(xlim=DETAIL_X, ylim=DETAIL_Y, xlabel="$z_1$", ylabel="$z_2$")
    detail.set_xticks([-0.93, -0.90, -0.88])
    detail.set_yticks([0, 0.5])
    detail.tick_params(labelsize=7.0)

    q = 0.83
    angles = np.linspace(0, np.degrees(np.arccos(0.995)), 601)
    cosines = np.cos(np.radians(angles))
    supports = np.stack([np.full_like(angles, q), angular_support(q, cosines, 2),
                         angular_support(q, cosines, 3)])
    winners = np.argmax(supports, axis=0)
    right.set_title("(b) Direction selects the worst step", loc="left", pad=25)
    for values, color, style, label in zip(
        supports, (INK, BLUE, ORANGE), ("--", "-", "-."),
        ("step 1", "step 2", "step 3"),
    ):
        right.plot(angles, values, color=color, linestyle=style, linewidth=1.5, label=label)
    # Colored strip describes which existing support formula is largest.
    switches = np.r_[0, np.flatnonzero(np.diff(winners)) + 1, len(angles) - 1]
    for start, end in zip(switches[:-1], switches[1:]):
        winner = int(winners[start])
        color = (INK, BLUE, ORANGE)[winner]
        right.plot([angles[start], angles[end]], [1.035, 1.035], color=color,
                   linewidth=4, transform=right.get_xaxis_transform(), clip_on=False,
                   solid_capstyle="butt")
        right.text((angles[start] + angles[end]) / 2, 1.065, str(winner + 1),
                   color=color, ha="center", transform=right.get_xaxis_transform(),
                   fontsize=7.5)
    right.text(0.025, 0.985, "worst step", color=INK, ha="left", va="top",
               transform=right.transAxes, fontsize=7.0)
    marker_m = np.array([100.0, 30.0, 20.0])
    marker_c = (marker_m**2 - 1) / (marker_m**2 + 1)
    marker_angles = np.degrees(2 * np.arctan(1 / marker_m))
    b2, b3 = angular_support(q, marker_c, 2), angular_support(q, marker_c, 3)
    for actual, lower, upper in ((b2, [0.821, 0.840, 0.853], [0.822, 0.841, 0.854]),
                                 (b3, [0.805, 0.835, 0.856], [0.806, 0.836, 0.857])):
        if not np.all((actual > lower) & (actual < upper)):
            raise AssertionError("plotted supports disagree with the exact table intervals")
    marker_values = np.max(np.stack([np.full(3, q), b2, b3]), axis=0)
    right.scatter(marker_angles, marker_values, c=[INK, BLUE, ORANGE], s=22, zorder=5)
    span = angles[-1] - angles[0]
    right.set(xlim=(angles[0] - 0.02 * span, angles[-1] + 0.035 * span),
              ylim=(0.791, 0.867),
              xlabel="Angle to observed step (degrees)",
              ylabel="Directional support / $d$")
    right.set_xticks([0, 2, 4, angles[-1]],
                     labels=["0\n$c$=1", "2", "4", "5.73\n$c$=0.995"])
    right.set_yticks([0.80, 0.82, 0.84, 0.86])
    right.legend(loc="lower right", frameon=False, handlelength=2.2, borderpad=0)
    for axis in (left, detail, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3, width=0.7)
    for axis in (left, right):
        axis.tick_params(labelsize=7.5)

    # State the anisotropy of panel (c) on the panel itself, measured from the
    # finished layout rather than assumed from the requested geometry.
    fig.canvas.draw()

    def axis_scales(axis):
        box = axis.get_window_extent()
        (x0, x1), (y0, y1) = axis.get_xlim(), axis.get_ylim()
        return box.width / (x1 - x0), box.height / (y1 - y0)

    detail_x, detail_y = axis_scales(detail)
    main_x, _ = axis_scales(left)
    stretch = detail_x / detail_y
    if not 8.0 <= detail_x / main_x <= 60.0:
        raise AssertionError("detail magnification left its legible range")
    detail.set_title(f"(c) Boundary strip, $z_1$ stretched {stretch:.0f}$\\times$",
                     loc="left", pad=6)

    for folder in (HERE / "figs", HERE / "artifacts"):
        folder.mkdir(exist_ok=True)
    fig.savefig(HERE / "figs/fig_directional_geometry.pdf")
    fig.savefig(HERE / "artifacts/fig_directional_geometry.svg")
    fig.savefig(HERE / "artifacts/fig_directional_geometry.png", dpi=300)
    plt.close(fig)
    strip_svg_provenance(HERE / "artifacts/fig_directional_geometry.svg")
    with (HERE / "artifacts/directional_support_plot.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["angle_degrees", "cosine", "step_1", "step_2", "step_3", "worst_step"])
        writer.writerows(zip(angles, cosines, *supports, winners + 1))
    print("Directional figure generated; exact-witness and table-interval checks passed.")


if __name__ == "__main__":
    main()
