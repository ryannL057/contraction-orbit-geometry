"""Create the analytic contraction-bound sensitivity figure used in Section 6."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

MPL_CONFIG = Path("/tmp/mathematics-mpl")
MPL_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(MPL_CONFIG)

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
TRUE_FACTOR = 0.9
QBAR_MIN = TRUE_FACTOR
QBAR_MAX = 0.999
SELECTED_QBARS = (0.9, 0.95, 0.98, 0.99, 0.995, 0.999)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "lines.linewidth": 1.8,
    }
)


def radius_slack(qbar: float) -> float:
    """Picard radius divided by the exact remaining distance to the fixed point."""
    return qbar * (1.0 - TRUE_FACTOR) / (TRUE_FACTOR * (1.0 - qbar))


def first_acceptance_state(qbar: float) -> int:
    """First k >= 1 for which h_k > R_{k-1}, with a strict closed-tail test."""
    for k in range(1, 100_000):
        state = 1.0 - 2.0 * TRUE_FACTOR**k
        increment = 2.0 * (1.0 - TRUE_FACTOR) * TRUE_FACTOR ** (k - 1)
        radius = qbar * increment / (1.0 - qbar)
        if state > radius:
            return k
    raise RuntimeError("acceptance index exceeded the analytic search range")


def main() -> None:
    qbars = np.linspace(QBAR_MIN, QBAR_MAX, 600)
    acceptance = np.asarray([first_acceptance_state(float(qbar)) for qbar in qbars])
    slack = np.asarray([radius_slack(float(qbar)) for qbar in qbars])

    csv_path = HERE / "artifacts/synthetic_qbar_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["qbar", "first_acceptance_state", "radius_over_exact_tail"])
        for qbar, step, ratio in zip(qbars, acceptance, slack):
            writer.writerow([f"{qbar:.12f}", int(step), f"{ratio:.12f}"])

    selected = {
        f"{qbar:.3f}": {
            "first_acceptance_state": first_acceptance_state(qbar),
            "radius_over_exact_tail": radius_slack(qbar),
        }
        for qbar in SELECTED_QBARS
    }
    summary = {
        "family": "F(h)=1+0.9(h-1), h0=-1, decision boundary h=0",
        "true_factor": TRUE_FACTOR,
        "qbar_range": [QBAR_MIN, QBAR_MAX],
        "selected": selected,
    }
    json_path = HERE / "artifacts/synthetic_qbar_sweep.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    figure, left = plt.subplots(figsize=(5.2, 2.4))
    right = left.twinx()
    left.plot(qbars, acceptance, color="#0072B2", label="first accepted iterate")
    right.plot(
        qbars,
        slack,
        color="#E76F51",
        linestyle="--",
        label="radius / exact tail",
    )
    left.set_xlim(QBAR_MIN, QBAR_MAX)
    left.set_xlabel(r"certified upper bound $\bar q$")
    left.set_ylabel("first accepted iterate", color="#0072B2")
    right.set_ylabel("radius / exact tail", color="#E76F51")
    right.set_yscale("log")
    left.tick_params(axis="y", colors="#0072B2")
    right.tick_params(axis="y", colors="#E76F51")
    right.spines["top"].set_visible(False)
    right.grid(False)
    lines = left.get_lines() + right.get_lines()
    left.legend(lines, [line.get_label() for line in lines], loc="upper left")
    figure.savefig(HERE / "figs/fig_synthetic_qbar_sweep.pdf")
    plt.close(figure)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
