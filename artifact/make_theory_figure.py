#!/usr/bin/env python3
"""Draw the geometry behind the exact information theorem.

The canvas is fixed near the MDPI manuscript's full-column width.  The PDF
used by LaTeX stays in ``figs/``; the editable SVG and 600 dpi PNG preview are
kept with the other reproducibility artifacts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathematics-mpl")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1788134400")  # 2026-08-31 00:00 UTC

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle

from figure_hygiene import strip_svg_provenance


HERE = Path(__file__).resolve().parent
OUTPUTS = {
    "pdf": HERE / "figs/fig_information_ball.pdf",
    "svg": HERE / "artifacts/fig_information_ball.svg",
    "png": HERE / "artifacts/fig_information_ball.png",
}

FIGURE_WIDTH_IN = 5.50
FIGURE_HEIGHT_IN = 2.25
CIRCLE_RADIUS = 1.0
CALLOUT_SAFE_RADIUS = 0.93
OUTSIDE_LABEL_RADIUS = 1.04

# Panels (b) and (c) draw orbits with the same contraction factor and the same
# number of iterates, so the only difference a reader can see between them is
# where the tie boundary sits.  The factor is chosen so that the drawn iterates
# stay separated and the omitted tail is still long enough to render as dashes
# at column width; a faster factor collapses the last dots into the fixed-point
# marker.
ORBIT_RATIO = 0.62
ORBIT_STEPS = 3

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "savefig.bbox": None,
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": "mathematics-information-ball-v1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

ORANGE = "#D55E00"
BLUE = "#0072B2"
GREEN = "#009E73"
GREY = "#666666"


@dataclass(frozen=True)
class PanelLabels:
    """Text groups with different geometric layout contracts."""

    headers: tuple[Artist, ...]
    inside_circle: tuple[Artist, ...] = ()
    outside_circle: tuple[Artist, ...] = ()
    boundary_x: float | None = None


def base_axis(axis: plt.Axes, panel: str, title: str) -> tuple[Artist, Artist]:
    axis.set_aspect("equal")
    axis.set_xlim(-1.28, 1.28)
    axis.set_ylim(-1.18, 1.36)
    axis.set_xticks([])
    axis.set_yticks([])
    panel_label = axis.text(
        0.00,
        1.025,
        f"({panel})",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
        fontsize=10.0,
    )
    title_label = axis.text(
        0.15,
        1.025,
        title,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.0,
    )
    for spine in axis.spines.values():
        spine.set_visible(False)
    return panel_label, title_label


def information_circle(axis: plt.Axes, *, fill_alpha: float = 0.08) -> None:
    """Draw the uncertainty ball with a crisp vector outline."""

    axis.add_patch(
        Circle(
            (0, 0),
            CIRCLE_RADIUS,
            facecolor=to_rgba(BLUE, fill_alpha),
            edgecolor=BLUE,
            linewidth=1.2,
        )
    )


def draw_orbit(
    axis: plt.Axes,
    path_x: np.ndarray,
    fixed_point: float,
    *,
    marker_color: str,
) -> None:
    """Draw finite iterates, the undrawable tail, and the fixed point.

    The figure exists to separate finite iterates from their limit, so the
    limit never shares a marker with an iterate: round dots on a solid line are
    iterates, the dotted segment stands for the iterates that are omitted, and
    the diamond is the fixed point.  Both panels use this grammar, and the
    diamond takes the colour of the region the fixed point ends up in.
    """

    axis.plot(
        path_x,
        np.zeros_like(path_x),
        color=GREEN,
        marker="o",
        markersize=3.0,
        linewidth=1.4,
        zorder=4,
    )
    axis.plot(
        [path_x[-1], fixed_point],
        [0, 0],
        color=GREEN,
        linestyle=(0, (1.2, 1.8)),
        linewidth=1.3,
        zorder=4,
    )
    axis.scatter(
        [fixed_point],
        [0],
        s=24,
        marker="D",
        facecolor="white",
        edgecolor=marker_color,
        zorder=6,
    )
    axis.scatter([0], [0], s=22, facecolor="white", edgecolor="black", zorder=5)


def draw_information_ball(axis: plt.Axes) -> PanelLabels:
    headers = base_axis(axis, "a", "Same observed values")
    information_circle(axis, fill_alpha=0.10)
    # The fixed interior lattice shows the filled ball without making the
    # theorem look like a claim about a finite sample.
    coordinates = np.linspace(-0.8, 0.8, 9)
    points = np.asarray(
        [
            (x, y)
            for x in coordinates
            for y in coordinates
            if x * x + y * y <= 0.82**2
        ]
    )
    axis.scatter(
        points[:, 0],
        points[:, 1],
        s=5,
        color=BLUE,
        alpha=0.48,
        linewidths=0,
    )
    axis.scatter([0], [0], s=22, facecolor="white", edgecolor="black", zorder=5)
    axis.text(0.06, -0.11, "$v$", ha="left", va="top")
    axis.annotate(
        "",
        xy=(0.72, 0.70),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 1.0},
    )
    axis.text(0.40, 0.25, r"$R$", color=BLUE)
    # Both predecessors sit at the same observed distance. Naming that distance
    # on each segment is what carries "same observed values, different
    # direction"; the caption also refers to d, so it has to be in the panel.
    distance_labels = []
    for angle, label in ((205, "$u_1$"), (315, "$u_2$")):
        radians = np.deg2rad(angle)
        direction = np.asarray([np.cos(radians), np.sin(radians)])
        point = 1.22 * direction
        axis.scatter(*point, marker="x", s=24, color=GREY)
        axis.plot([0, point[0]], [0, point[1]], color=GREY, linestyle=":", linewidth=0.8)
        axis.text(point[0], point[1] - 0.10, label, ha="center", va="top")
        midpoint = 0.70 * direction
        distance_labels.append(
            axis.text(
                midpoint[0],
                midpoint[1],
                "$d$",
                ha="center",
                va="center",
                color=GREY,
                # The white background opens a gap in the interior lattice so
                # the label stays legible at column width.
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
                zorder=6,
            )
        )
    information_label = axis.text(
        0,
        1.075,
        r"$\mathcal{U}(\mathcal{I})=B(0,R)$",
        ha="center",
        va="bottom",
        color=BLUE,
    )
    return PanelLabels(
        headers=headers,
        inside_circle=tuple(distance_labels),
        outside_circle=(information_label,),
    )


def draw_crossing(axis: plt.Axes) -> PanelLabels:
    headers = base_axis(axis, "b", "Strict violation")
    information_circle(axis)
    # The boundary sits far enough inside the ball that a middle iterate, not
    # merely the last drawn one, is visibly past it.
    boundary = 0.45
    axis.axvline(boundary, color=ORANGE, linestyle="--", linewidth=1.3)
    boundary_label = axis.text(
        boundary - 0.05,
        1.075,
        "tie boundary",
        color=ORANGE,
        ha="right",
        va="bottom",
        fontsize=8.5,
    )
    fixed_point = 0.90
    path_x = ORBIT_RATIO ** np.arange(ORBIT_STEPS) * -fixed_point + fixed_point
    draw_orbit(axis, path_x, fixed_point, marker_color=GREEN)
    axis.text(-0.04, -0.13, "$v$", ha="right", va="top")
    axis.text(fixed_point - 0.09, -0.16, "$h^*$", ha="right", va="top", color=GREEN)
    margin_label = axis.text(
        0.0,
        0.67,
        r"$\mu(v)<R$",
        color=ORANGE,
        ha="center",
        va="center",
    )
    # Raised and nudged left so the two-line callout clears both the tie
    # boundary on the right and the ball outline at its lower corners; the
    # feasible window here is only about a tenth of the radius wide.
    outcome_label = axis.text(
        -0.06,
        -0.33,
        "crosses in\nfinite time",
        color=GREEN,
        ha="center",
        va="top",
        fontsize=9.0,
        linespacing=1.05,
    )
    return PanelLabels(
        headers=headers,
        inside_circle=(margin_label, outcome_label),
        outside_circle=(boundary_label,),
        boundary_x=boundary,
    )


def draw_tangent(axis: plt.Axes) -> PanelLabels:
    headers = base_axis(axis, "c", "Equality")
    information_circle(axis)
    boundary = 1.0
    axis.axvline(boundary, color=ORANGE, linestyle="--", linewidth=1.3)
    boundary_label = axis.text(
        boundary - 0.05,
        1.075,
        "tie boundary",
        color=ORANGE,
        ha="right",
        va="bottom",
        fontsize=8.5,
    )
    fixed_point = 1.0
    path_x = ORBIT_RATIO ** np.arange(ORBIT_STEPS) * -fixed_point + fixed_point
    draw_orbit(axis, path_x, fixed_point, marker_color=ORANGE)
    axis.text(-0.04, -0.13, "$v$", ha="right", va="top")
    axis.text(fixed_point - 0.09, -0.16, "$h^*$", ha="right", va="top", color=ORANGE)
    margin_label = axis.text(
        0.0,
        0.67,
        r"$\mu(v)=R$",
        color=ORANGE,
        ha="center",
        va="center",
    )
    outcome_label = axis.text(
        0.0,
        -0.33,
        "finite iterates\nstay strict",
        color=GREEN,
        ha="center",
        va="top",
        fontsize=9.0,
        linespacing=1.05,
    )
    return PanelLabels(
        headers=headers,
        inside_circle=(margin_label, outcome_label),
        outside_circle=(boundary_label,),
        boundary_x=boundary,
    )


def artist_corners(artist: Artist, axis: plt.Axes, renderer: object) -> np.ndarray:
    """Return all four text-bounding-box corners in data coordinates."""

    display_bbox = artist.get_window_extent(renderer=renderer)
    display_corners = np.asarray(
        [
            [display_bbox.x0, display_bbox.y0],
            [display_bbox.x0, display_bbox.y1],
            [display_bbox.x1, display_bbox.y0],
            [display_bbox.x1, display_bbox.y1],
        ]
    )
    return axis.transData.inverted().transform(display_corners)


def assert_inside_circle(
    axis: plt.Axes,
    artist: Artist,
    renderer: object,
    *,
    safe_radius: float = CALLOUT_SAFE_RADIUS,
) -> None:
    """Fail if a callout drifts into the uncertainty-ball boundary."""

    data_corners = artist_corners(artist, axis, renderer)
    corner_radii = np.linalg.norm(data_corners, axis=1)
    if np.max(corner_radii) > safe_radius:
        raise RuntimeError(
            f"Unsafe label placement for {artist.get_text()!r} in panel "
            f"{axis.get_position()}: "
            f"radius {np.max(corner_radii):.3f} > {safe_radius:.3f}"
        )


def assert_outside_circle(axis: plt.Axes, artist: Artist, renderer: object) -> None:
    """Keep top annotations clear of the uncertainty-ball outline."""

    corner_radii = np.linalg.norm(artist_corners(artist, axis, renderer), axis=1)
    if np.min(corner_radii) < OUTSIDE_LABEL_RADIUS:
        raise RuntimeError(
            f"Top label touches the circle in panel {axis.get_position()}: "
            f"radius {np.min(corner_radii):.3f} < {OUTSIDE_LABEL_RADIUS:.3f}"
        )


def assert_clear_of_boundary(
    axis: plt.Axes,
    artist: Artist,
    renderer: object,
    boundary_x: float,
) -> None:
    """Fail if the tie-boundary rule would strike through a callout."""

    data_corners = artist_corners(artist, axis, renderer)
    left, right = np.min(data_corners[:, 0]), np.max(data_corners[:, 0])
    if left <= boundary_x <= right:
        raise RuntimeError(
            f"The tie boundary at x={boundary_x:.2f} crosses "
            f"{artist.get_text()!r} spanning [{left:.2f}, {right:.2f}]"
        )


def assert_no_overlap(first: Artist, second: Artist, renderer: object) -> None:
    """Require a visible gap between header and top-annotation text."""

    first_bbox = first.get_window_extent(renderer=renderer).padded(2.0)
    second_bbox = second.get_window_extent(renderer=renderer).padded(2.0)
    if first_bbox.overlaps(second_bbox):
        raise RuntimeError(
            f"Text labels overlap: {first.get_text()!r} and {second.get_text()!r}"
        )


def validate_layout(
    figure: plt.Figure,
    labelled_artists: tuple[tuple[plt.Axes, PanelLabels], ...],
) -> None:
    """Validate callout padding and prevent canvas-level text clipping."""

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()

    for axis, labels in labelled_artists:
        for artist in labels.inside_circle:
            assert_inside_circle(axis, artist, renderer)
            if labels.boundary_x is not None:
                assert_clear_of_boundary(axis, artist, renderer, labels.boundary_x)
        for artist in labels.outside_circle:
            assert_outside_circle(axis, artist, renderer)
            for header in labels.headers:
                assert_no_overlap(header, artist, renderer)

    canvas = figure.bbox
    for axis in figure.axes:
        for text_artist in axis.texts:
            bbox = text_artist.get_window_extent(renderer=renderer)
            if (
                bbox.x0 < canvas.x0
                or bbox.y0 < canvas.y0
                or bbox.x1 > canvas.x1
                or bbox.y1 > canvas.y1
            ):
                raise RuntimeError(f"Text is clipped by the figure canvas: {text_artist.get_text()!r}")


def main() -> None:
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        facecolor="white",
    )
    information_labels = draw_information_ball(axes[0])
    crossing_labels = draw_crossing(axes[1])
    tangent_labels = draw_tangent(axes[2])
    figure.subplots_adjust(left=0.025, right=0.985, bottom=0.07, top=0.86, wspace=0.14)
    validate_layout(
        figure,
        (
            (axes[0], information_labels),
            (axes[1], crossing_labels),
            (axes[2], tangent_labels),
        ),
    )

    for output in OUTPUTS.values():
        output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUTS["svg"])
    figure.savefig(OUTPUTS["pdf"])
    figure.savefig(OUTPUTS["png"], dpi=600)
    plt.close(figure)

    # Matplotlib's path serializer leaves spaces at physical line endings.
    # Strip them so the tracked editable source passes repository whitespace
    # checks without changing any SVG geometry.
    svg_text = OUTPUTS["svg"].read_text(encoding="utf-8")
    OUTPUTS["svg"].write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    strip_svg_provenance(OUTPUTS["svg"])
    for output in OUTPUTS.values():
        print(output)


if __name__ == "__main__":
    main()
