"""Create monDEQ stopping and q-star figures from the archived 10,000-image run."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

# Select the headless backend before Matplotlib reads a site-specific
# MPLBACKEND value. These release figures do not need an interactive backend.
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathematics-mpl")

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
TRACES = HERE / "artifacts/mondeq_mnist10k_traces.npz"
RUN = HERE / "artifacts/mondeq_mnist10k.json"
CSV_PATH = HERE / "artifacts/mondeq_settle_10k.csv"
JSON_PATH = HERE / "artifacts/mondeq_settle_10k.json"
QSTAR_CSV_PATH = HERE / "artifacts/mondeq_qstar_10k.csv"
QSTAR_JSON_PATH = HERE / "artifacts/mondeq_qstar_10k.json"
T_MAX = 60

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.2,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
        "lines.linewidth": 1.8,
    }
)

PICARD_RULES = [
    (
        "Picard--margin test",
        "t_operator_enclosed_picard_test",
        "#E76F51",
        "-",
    ),
    (
        r"released relative $10^{-5}$",
        "t_damped_picard_released_relative_1e-5",
        "#264653",
        ":",
    ),
    ("relative, zero-flip calibration", "t_calibration_zero_flip_relative", "#0072B2", "--"),
    ("relative, matched-mean calibration", "t_calibration_matched_mean_relative", "#2A9D8F", "-."),
]

PR_RULES = [
    (
        "one-step test on PR candidates",
        "t_pr_candidate_operator_enclosed_test",
        "#E76F51",
        "-",
    ),
    (
        r"released PR relative $10^{-5}$",
        "t_pr_released_relative_1e-5",
        "#264653",
        ":",
    ),
]

RULES = PICARD_RULES + PR_RULES

PLOT_LABELS = {
    "t_operator_enclosed_picard_test": "Picard--margin",
    "t_damped_picard_released_relative_1e-5": r"released $10^{-5}$",
    "t_calibration_zero_flip_relative": "zero-change",
    "t_calibration_matched_mean_relative": "matched-mean",
    "t_pr_candidate_operator_enclosed_test": "one-step",
    "t_pr_released_relative_1e-5": r"released $10^{-5}$",
}


def ecdf(release: np.ndarray, maximum: int = T_MAX) -> tuple[np.ndarray, np.ndarray]:
    steps = np.arange(1, maximum + 1)
    censored = np.where(release > 0, release, maximum + 1)
    return steps, np.asarray([(censored <= step).mean() for step in steps])


def main() -> None:
    traces = np.load(TRACES)
    run = json.loads(RUN.read_text(encoding="utf-8"))
    changed = traces["changed"]
    n = changed.shape[0]
    q_upper = float(traces["q"][0])
    stats: dict[str, dict[str, float | int | str]] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for label, key, _colour, _style in RULES:
        release = traces[key]
        released = release > 0
        rule_name = key.removeprefix("t_")
        archived = run["rules"][rule_name]
        difference_key = (
            "step_300_reference_differences"
            if rule_name.startswith("pr_")
            else "later_changed"
        )
        stats[key] = {
            "label": label.replace("$", ""),
            **archived,
            "difference_count": archived[difference_key],
        }
        curves[key] = ecdf(release)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step"] + [key for _, key, _, _ in RULES])
        x_values = curves[RULES[0][1]][0]
        for row, step in enumerate(x_values):
            writer.writerow([step] + [f"{curves[key][1][row]:.6f}" for _, key, _, _ in RULES])

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.45))
    panels = (
        (
            axes[0],
            PICARD_RULES,
            T_MAX,
            "(a) Damped Picard recurrence",
            "Picard iteration",
            1,
        ),
        (
            axes[1],
            PR_RULES,
            25,
            "(b) Released PR candidates",
            "PR candidate index",
            1,
        ),
    )
    for axis, rules, maximum, title, x_label, legend_columns in panels:
        axis.axhline(0.5, color="#8C8C8C", linewidth=0.7, alpha=0.35)
        for label, key, colour, style in reversed(rules):
            x_values, y_values = curves[key]
            keep = x_values <= maximum
            stat = stats[key]
            axis.plot(
                x_values[keep],
                y_values[keep],
                color=colour,
                linestyle=style,
                zorder=4 if "operator_enclosed" in key else 3,
                label=f"{PLOT_LABELS[key]}: {stat['difference_count']}/{n:,}",
            )
            axis.plot(
                [stat["median"]],
                [0.5],
                marker="o",
                markersize=3.2,
                color=colour,
                zorder=5,
            )
        axis.set_xlim(1, maximum)
        axis.set_ylim(0, 1.02)
        axis.set_xlabel(x_label)
        axis.set_title(title, loc="left")
        axis.legend(
            loc="lower right",
            ncol=legend_columns,
            columnspacing=0.9,
            handlelength=2.0,
            frameon=True,
            framealpha=0.9,
            facecolor="white",
            edgecolor="none",
        )
    axes[0].set_ylabel(f"fraction satisfying rule\n($n={n:,}$)")
    figure.savefig(HERE / "figs/fig_mondeq_certification.pdf")
    plt.close(figure)

    qstar = traces["qstar"][:, :T_MAX]
    increments = traces["d"][:, :T_MAX]
    margins = traces["margin"][:, :T_MAX]
    steps = np.arange(1, T_MAX + 1)
    q10, q50, q90 = np.quantile(qstar, [0.1, 0.5, 0.9], axis=0)
    margin_ratio = np.median(margins / margins[:, [1]], axis=0)
    increment_ratio = np.median(increments / increments[:, [1]], axis=0)

    figure, axes = plt.subplots(1, 2, figsize=(6.7, 2.35))
    axes[0].fill_between(steps, q10, q90, color="#E76F51", alpha=0.18, linewidth=0)
    axes[0].plot(steps, q50, color="#E76F51", label="median $q_t^*$")
    axes[0].axhline(q_upper, color="#264653", linestyle="--", label=r"certified $\bar q$")
    axes[0].set_xlim(1, T_MAX)
    axes[0].set_ylim(0, 1.005)
    axes[0].set_xlabel("iteration $t$")
    axes[0].set_ylabel(r"decision threshold $q_t^*$")
    axes[0].set_title("(a) Adaptive decision threshold", loc="left")
    axes[0].axvline(
        15,
        color="#8C8C8C",
        linewidth=0.9,
        linestyle=":",
        alpha=0.8,
        label=r"median acceptance ($t=15$)",
    )
    axes[0].legend(loc="lower right")

    axes[1].plot(steps[1:], margin_ratio[1:], color="#2A9D8F", label="normalised margin / step 2")
    axes[1].plot(steps[1:], increment_ratio[1:], color="#0072B2", linestyle="--", label="increment / step 2")
    axes[1].axhline(1, color="#8C8C8C", linewidth=0.7)
    axes[1].set_yscale("log")
    axes[1].set_xlim(2, T_MAX)
    axes[1].set_xlabel("iteration $t$")
    axes[1].set_ylabel("median relative scale")
    axes[1].set_title("(b) Margin and increment scales", loc="left")
    axes[1].axvline(
        15,
        color="#8C8C8C",
        linewidth=0.9,
        linestyle=":",
        alpha=0.8,
        label=r"median acceptance ($t=15$)",
    )
    axes[1].legend(loc="best")
    figure.savefig(HERE / "figs/fig_mondeq_qstar.pdf")
    plt.close(figure)

    with QSTAR_CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "qstar_p10", "qstar_median", "qstar_p90", "margin_ratio", "increment_ratio"])
        for index, step in enumerate(steps):
            writer.writerow([step, q10[index], q50[index], q90[index], margin_ratio[index], increment_ratio[index]])

    summary = {
        "instance": "fc_mondeq_mnist_complete_test_set",
        "n": n,
        "q_upper": q_upper,
        "q_reported_upward_12dp": float(np.ceil(q_upper * 1e12) / 1e12),
        "horizon": int(changed.shape[1]),
        "rules": stats,
    }
    qstar_summary = {
        "n": n,
        "q_upper": q_upper,
        "qstar_median_at_15": float(q50[14]),
        "fraction_above_q_upper_at_15": float((qstar[:, 14] > q_upper).mean()),
        "fraction_above_q_upper_at_20": float((qstar[:, 19] > q_upper).mean()),
        "fraction_above_q_upper_at_52": float((qstar[:, 51] > q_upper).mean()),
    }
    with JSON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    with QSTAR_JSON_PATH.open("w", encoding="utf-8") as handle:
        json.dump(qstar_summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"settling": summary, "qstar": qstar_summary}, indent=2))


if __name__ == "__main__":
    main()
