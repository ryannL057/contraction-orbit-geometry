#!/usr/bin/env python3
"""Draw docs/figures/overview.png. Needs matplotlib: pip install -e ".[dev]"

The right panel reads first_certified.csv, which is written by
python examples/mondeq_window.py --csv docs/figures/first_certified.csv
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contraction_orbits import classical_bound, window_support, worst_case_map

HERE = Path(__file__).resolve().parent
EXACT, CLASSICAL = "#257de0", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "text.color": INK,
    }
)


def reach_outline(q: float, steps: int, points: int = 1440) -> np.ndarray:
    """Boundary of the smallest convex set that holds every possible next iterate.

    The half-planes <e, z> <= window_support(q, -<e, xi>) bound it; consecutive ones meet
    at its boundary points. Here v = 0, xi = (1, 0) and d = 1.
    """
    angle = np.linspace(0, 2 * np.pi, points, endpoint=False)
    normal = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    height = window_support(q, -normal[:, 0], steps)
    following = np.roll(normal, -1, axis=0), np.roll(height, -1)
    corners = [
        np.linalg.solve(np.stack([n, m]), [h, g])
        for n, h, m, g in zip(normal, height, *following, strict=True)
    ]
    return np.array([*corners, corners[0]])


def draw_reach(ax, q: float = 0.9) -> None:
    u, v = np.array([-1.0, 0.0]), np.zeros(2)
    ball = classical_bound(q, 3) * np.exp(1j * np.linspace(0, 2 * np.pi, 400))
    ax.fill(ball.real, ball.imag, color=CLASSICAL, alpha=0.08, lw=0)
    ax.plot(ball.real, ball.imag, color=CLASSICAL, lw=2)
    outline = reach_outline(q, 3)
    ax.fill(*outline.T, color="white", lw=0)
    ax.fill(*outline.T, color=EXACT, alpha=0.12, lw=0)
    ax.plot(*outline.T, color=EXACT, lw=2)

    F = worst_case_map(u, v, a=np.array([1.0, 0.0]), q=q, step=3)
    path = [v]
    for _ in range(3):
        path.append(F(path[-1]))
    path = np.array(path)
    arrow = {"arrowstyle": "-|>", "color": INK, "lw": 1.6, "shrinkA": 0, "shrinkB": 3.5}
    ax.annotate("", xy=v, xytext=u, arrowprops=arrow)
    ax.text(-1.62, 0.95, "ruled out", ha="center", va="center", color=SOFT)
    ax.plot(*path.T, color=SOFT, lw=1.2, zorder=3)
    ax.scatter(*path[1:].T, s=42, color=SOFT, edgecolor="white", linewidth=1.2, zorder=4)
    ax.scatter(*np.array([u, v]).T, s=42, color=INK, edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate("u", u, xytext=(-7, 8), textcoords="offset points", ha="center", style="italic")
    ax.annotate("v", v, xytext=(4, 8), textcoords="offset points", ha="center", style="italic")
    for k, (offset, point) in enumerate(
        zip([(9, -3), (8, -12), (-10, -4)], path[1:], strict=True), 1
    ):
        ax.annotate(
            str(k), point, xytext=offset, textcoords="offset points", ha="center", color=SOFT
        )

    ax.set_aspect("equal")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.axis("off")
    ax.set_title(
        "Bounds on the next three iterates, after one step u → v", fontsize=10.5, loc="center"
    )


def draw_certified(ax) -> None:
    with (HERE / "first_certified.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    iteration = np.array([0] + [int(row["iteration"]) for row in rows])
    for name, color in (("exact", EXACT), ("classical", CLASSICAL)):
        counts = np.array([0] + [int(row[name]) for row in rows])
        ax.step(iteration, 100 * counts.cumsum() / counts.sum(), where="post", color=color, lw=2)
    ax.set_xlim(4, 20)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(4, 21, 4))
    ax.set_yticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    ax.set_xlabel("iteration")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(
        "Test images whose class is certified for three more iterates", fontsize=10.5, loc="center"
    )
    ax.annotate(
        "0.90 iterations earlier\non average",
        xy=(8.05, 45),
        xytext=(11.2, 38),
        color=INK,
        va="center",
        arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.8},
    )


def main() -> None:
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(8.8, 4.0), width_ratios=[1, 1.15], layout="constrained"
    )
    draw_reach(left)
    draw_certified(right)
    handles = [plt.Line2D([], [], color=color, lw=2) for color in (EXACT, CLASSICAL)]
    figure.legend(
        handles,
        ["exact bound (this paper)", "classical bound"],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    figure.savefig(HERE / "overview.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
