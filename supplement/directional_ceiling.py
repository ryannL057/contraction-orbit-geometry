#!/usr/bin/env python3
"""How much any all-future directional law can ever gain, at every factor and angle.

Every scaled-rotation value b_k(q, c) is realised by an explicit globally
compatible planar map (Appendix, identity (A5); `measure_all_future_gap.py`),
so

    sup_k b_k(q, c)  <=  true all-future directional support at (q, c),

whatever the unknown extremal maps are. The norm-only radius is q/(1 - q).
Their ratio

    ceiling(q, c) = (q / (1 - q)) / sup_k b_k(q, c)

is therefore an upper bound on the factor by which any all-future directional
law can shrink the norm-only radius at (q, c). It is not the gain of a proved
law; on the aligned edge c = 1 with q <= q_dagger the gain is exact and equals
1/(1 - q), because there the support is exactly q (thm:all-future-backward).

Numerics only ever make the printed ceiling larger: the angle grid samples
attained values, so the grid maximum is itself an attained lower bound on
sup_k b_k, and a finite horizon count only omits attained values. The local
refinement below narrows the slack; it cannot make a printed ceiling invalid.

The worst horizon reported alongside is the argmax over the rotation family
only. It describes where the attained lower bound peaks; it is not a proved
worst step outside the regimes of thm:angular-future.

The q -> 1 edge is computed from the continuum limit q = e^{-eps}, k = x/eps,
theta = phi*eps: sum_j q^j e^{ij theta} -> (1/eps) (1 - e^{-x(1 - i phi)})/(1 - i phi),
so ceiling(q, c) -> 1 / sup_{x, phi} ( -c Re g + sqrt(1 - c^2) Im g ).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
QBAR = 0.902921159332
Q_DAGGER = 0.85316953
GRID_Q = [round(0.02 + 0.01 * i, 2) for i in range(97)]          # 0.02 .. 0.98
GRID_C = [round(0.01 * j, 2) for j in range(101)]                # 0.00 .. 1.00
TAIL_TOL = 1e-9


def horizon_count(q: float, tol: float = TAIL_TOL) -> int:
    """Smallest K with q^(K+1)/(1-q) <= tol, so omitted b_k differ from b_K by <= tol."""
    return int(math.ceil(math.log(tol * (1.0 - q)) / math.log(q))) + 1


def partial_sums(q: float, theta: np.ndarray, horizon: int) -> np.ndarray:
    z = q * np.exp(1j * theta)
    powers = np.cumprod(np.broadcast_to(z, (horizon, theta.size)), axis=0)
    return np.cumsum(powers, axis=0)          # shape (horizon, angles); row k-1 is S_k


def objective(c: float, sums: np.ndarray) -> np.ndarray:
    sine = math.sqrt(max(0.0, 1.0 - c * c))
    return -c * sums.real + sine * sums.imag


def refine(q: float, c: float, k: int, theta0: float, width: float,
           samples: int = 4001, rounds: int = 3) -> float:
    """Dense local angle search at horizons k-2..k+2 around a coarse maximiser."""
    best = -math.inf
    for horizon in range(max(1, k - 2), k + 3):
        lo, hi = max(0.0, theta0 - width), min(math.pi, theta0 + width)
        centre = theta0
        for _ in range(rounds):
            theta = np.linspace(lo, hi, samples)
            values = objective(c, partial_sums(q, theta, horizon)[horizon - 1])
            index = int(np.argmax(values))
            best = max(best, float(values[index]))
            centre = float(theta[index])
            span = (hi - lo) / samples * 4
            lo, hi = max(0.0, centre - span), min(math.pi, centre + span)
    return best


def support_and_horizon(q: float, c: float, coarse: int = 2001) -> tuple[float, int]:
    horizon = horizon_count(q)
    theta = np.linspace(0.0, math.pi, coarse)
    values = objective(c, partial_sums(q, theta, horizon))
    k_index, t_index = np.unravel_index(int(np.argmax(values)), values.shape)
    k = int(k_index) + 1
    refined = refine(q, c, k, float(theta[t_index]), math.pi / (coarse - 1) * 2)
    return max(float(values[k_index, t_index]), refined), k


def ceiling(q: float, c: float) -> tuple[float, float, int]:
    support, k = support_and_horizon(q, c)
    return (q / (1.0 - q)) / support, support, k


def limit_ceiling(c: float, x_max: float = 60.0, samples: int = 3001) -> float:
    """q -> 1 limit of ceiling(q, c) from the continuum formula in the docstring."""
    sine = math.sqrt(max(0.0, 1.0 - c * c))
    x = np.linspace(1e-4, x_max, samples)[:, None]
    phi = np.linspace(-40.0, 40.0, samples)[None, :]
    g = (1.0 - np.exp(-x * (1.0 - 1j * phi))) / (1.0 - 1j * phi)
    value = float(np.max(-c * g.real + sine * g.imag))
    return math.inf if value <= 0 else 1.0 / value


def build_record() -> dict:
    grid = {}
    for q in GRID_Q:
        horizon = horizon_count(q)
        theta = np.linspace(0.0, math.pi, 2001)
        sums = partial_sums(q, theta, horizon)
        row = {}
        for c in GRID_C:
            values = objective(c, sums)
            k_index, t_index = np.unravel_index(int(np.argmax(values)), values.shape)
            k = int(k_index) + 1
            support = max(float(values[k_index, t_index]),
                          refine(q, c, k, float(theta[t_index]), math.pi / 2000 * 2))
            row[f"{c:.2f}"] = {"support": support, "ceiling": (q / (1 - q)) / support,
                               "worst_rotation_horizon": k}
        grid[f"{q:.2f}"] = row

    network = {}
    for c in (0.0, 0.09, 0.106, 0.2):
        value, support, k = ceiling(QBAR, c)
        network[f"{c:.3f}"] = {"ceiling": value, "support": support,
                               "worst_rotation_horizon": k}
    network_by_c = {f"{c:.1f}": ceiling(QBAR, c)[2]
                    for c in (1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.0)}

    aligned = {f"{q:.2f}": ceiling(q, 1.0) for q in GRID_Q if q <= 0.85}
    aligned_max_gap = max(abs(v[1] - float(q)) for q, v in aligned.items())
    aligned_horizons = sorted({v[2] for v in aligned.values()})

    near_orthogonal_max = max(grid[f"{q:.2f}"][f"{c:.2f}"]["ceiling"]
                              for q in GRID_Q if q <= 0.95 for c in GRID_C if c <= 0.1)
    orthogonal_column = [grid[f"{q:.2f}"]["0.00"]["ceiling"] for q in GRID_Q]

    return {
        "description": "upper bound on the factor by which any all-future directional "
                       "law can shrink the norm-only radius, on a (q, c) grid; "
                       "sup_k b_k is an attained lower bound on the support",
        "qbar": QBAR,
        "q_dagger": Q_DAGGER,
        "grid_q": GRID_Q,
        "grid_c": GRID_C,
        "tail_tolerance": TAIL_TOL,
        "grid": grid,
        "network": network,
        "network_worst_rotation_horizon_by_c": network_by_c,
        "aligned_edge": {
            "max_abs_support_minus_q_for_q_le_0.85": aligned_max_gap,
            "worst_rotation_horizons": aligned_horizons,
            "note": "for c = 1 and q <= q_dagger the support is exactly q "
                    "(thm:all-future-backward), so the ceiling is exactly 1/(1-q) "
                    "and is attained by the proved law",
        },
        "near_orthogonal": {
            "max_ceiling_for_c_le_0.1_and_q_le_0.95": near_orthogonal_max,
            "orthogonal_column_monotone": bool(np.all(np.diff(orthogonal_column) > -1e-9)),
            "orthogonal_ceiling_at_q_0.98": grid["0.98"]["0.00"]["ceiling"],
        },
        "q_to_one_limit": {f"{c:.2f}": limit_ceiling(c)
                           for c in (0.0, 0.1, 0.106, 0.2, 0.3, 0.5, 0.7, 0.9)},
        "scope": "no rotation extremality is claimed at any parameter; the ceiling is "
                 "valid whether or not rotations are extremal, and the worst horizon "
                 "is the argmax within the attained rotation family only",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "directional_ceiling.json")
    parser.add_argument("--csv", type=Path,
                        default=HERE / "artifacts" / "directional_ceiling.csv")
    args = parser.parse_args()

    record = build_record()
    args.output.parent.mkdir(exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["q", "c", "angle_degrees", "sup_rotation_support",
                         "ceiling", "worst_rotation_horizon"])
        for q in GRID_Q:
            for c in GRID_C:
                cell = record["grid"][f"{q:.2f}"][f"{c:.2f}"]
                writer.writerow([f"{q:.2f}", f"{c:.2f}",
                                 f"{math.degrees(math.acos(c)):.4f}",
                                 f"{cell['support']:.10f}", f"{cell['ceiling']:.10f}",
                                 cell["worst_rotation_horizon"]])

    net = record["network"]
    print("network factor %.12f: ceiling c=0 %.3f, c=0.09 %.3f, c=0.106 %.3f, c=0.2 %.3f"
          % (QBAR, net["0.000"]["ceiling"], net["0.090"]["ceiling"],
             net["0.106"]["ceiling"], net["0.200"]["ceiling"]))
    print("worst rotation horizon at the network factor by c:",
          record["network_worst_rotation_horizon_by_c"])
    print("aligned edge: max |sup b_k - q| for q<=0.85 = %.2e, horizons %s"
          % (record["aligned_edge"]["max_abs_support_minus_q_for_q_le_0.85"],
             record["aligned_edge"]["worst_rotation_horizons"]))
    print("near-orthogonal: max ceiling for c<=0.1, q<=0.95 = %.4f; c=0 at q=0.98: %.4f"
          % (record["near_orthogonal"]["max_ceiling_for_c_le_0.1_and_q_le_0.95"],
             record["near_orthogonal"]["orthogonal_ceiling_at_q_0.98"]))
    print("q -> 1 limits:", {k: round(v, 4) for k, v in record["q_to_one_limit"].items()})


if __name__ == "__main__":
    main()
