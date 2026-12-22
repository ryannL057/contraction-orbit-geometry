"""What an all-future directional bound could be worth at small angles, and
how deep a proof would have to reach.

Three quantities are computed for the contraction factor of the equilibrium
network studied in the manuscript.

*   The scaled-rotation value b_k(q, c) at each horizon. Every b_k is realised
    by an explicit globally compatible planar map, so sup_k b_k is a proved
    lower bound for the all-future directional support at that angle. It is
    therefore also a ceiling on what any future theorem can deliver.
*   The endpoint value b_inf = (q - c q^2)/(1 - q^2), the support of the
    classical localization ball, against the norm-only radius q/(1 - q).
*   The depth at which the endpoint-ball tail estimate finally drops below the
    early supports. Below that depth the tail, not the missing certificates,
    is what binds, so a proof has to reach at least that far.

A direct search over Kirszbraun-feasible configurations is also run at several
horizons. Any feasible configuration is realised by some compatible map, so
the search returns valid lower bounds on the true nonlinear support; matching
the rotation value is evidence, not proof, that the rotation family stays
extremal beyond the horizons the manuscript proves.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
QBAR = 0.902921159332
ANGLES = (0.0, 0.09, 0.2)
SEARCH_HORIZONS = (2, 3, 4, 6, 8, 10)


def rotation_supports(q: float, c: float, horizon: int,
                      samples: int = 400001) -> list[float]:
    angle = np.linspace(0.0, math.pi, samples)
    z = q * np.exp(1j * angle)
    partial = np.zeros_like(z)
    power = np.ones_like(z)
    sine = math.sqrt(max(0.0, 1 - c * c))
    out = []
    for _ in range(horizon):
        power = power * z
        partial = partial + power
        out.append(float(np.max(-c * partial.real + sine * partial.imag)))
    return out


def tail(q: float, c: float, horizon: int) -> float:
    centre = q * q / (1 - q * q)
    radius = q / (1 - q * q)
    best = math.inf
    for weight in np.logspace(-6, 2, 20000):
        inner = 1 - 4 * weight * centre * c + 4 * weight ** 2 * centre ** 2
        if inner < 0:
            continue
        best = min(best, -c * centre + weight * (centre ** 2 + radius ** 2)
                   + radius * math.sqrt(inner) + q ** (2 * horizon) / (4 * weight))
    return best


def feasible_search(q: float, c: float, horizon: int, restarts: int = 25,
                    seed: int = 0) -> float:
    dimension = horizon + 2
    step = np.zeros(dimension); step[0] = 1.0
    normal = np.zeros(dimension)
    normal[0] = c
    normal[1] = math.sqrt(max(0.0, 1 - c * c))
    rng = np.random.default_rng(seed)

    def pairs(flat):
        states = [np.zeros(dimension)] + list(flat.reshape(horizon, dimension))
        return [-step] + states[:-1], [np.zeros(dimension)] + states[1:]

    def constraints(flat):
        left, right = pairs(flat)
        return np.array([q * q * np.dot(left[i] - left[j], left[i] - left[j])
                         - np.dot(right[i] - right[j], right[i] - right[j])
                         for i in range(horizon + 1)
                         for j in range(i + 1, horizon + 1)])

    def objective(flat):
        return float(np.dot(normal, flat.reshape(horizon, dimension)[horizon - 1]))

    best = -math.inf
    for _ in range(restarts):
        start = rng.normal(scale=0.3, size=horizon * dimension)
        found = minimize(objective, start, method="SLSQP",
                         constraints=[{"type": "ineq", "fun": constraints}],
                         options={"maxiter": 800, "ftol": 1e-12})
        if np.min(constraints(found.x)) > -1e-8:
            best = max(best, -found.fun)
    return best


def measure(depth: int, run_search: bool) -> dict:
    q = QBAR
    norm_only = q / (1 - q)
    per_angle = {}
    for c in ANGLES:
        supports = rotation_supports(q, c, depth)
        peak = max(supports)
        crossing = next((k for k in range(1, depth + 1)
                         if max(supports[:k]) >= tail(q, c, k)), None)
        per_angle[str(c)] = {
            "rotation_supremum": peak,
            "argmax_horizon": int(np.argmax(supports)) + 1,
            "endpoint_support": (q - c * q * q) / (1 - q * q),
            "best_possible_gain": norm_only / peak,
            "tail_crossing_depth": crossing,
        }
    record = {
        "description": "value and depth of an all-future directional bound at "
                       "small angles, for the network's contraction factor",
        "qbar": q,
        "norm_only_radius_factor": norm_only,
        "angles": list(ANGLES),
        "depth_scanned": depth,
        "per_angle": per_angle,
        "scope": "the rotation values are attained, hence proved lower bounds; "
                 "no upper bound beyond the third horizon is claimed",
    }
    if run_search:
        record["extremal_check"] = {
            str(c): {
                str(k): {
                    "rotation": rotation_supports(q, c, k)[-1],
                    "feasible_search": feasible_search(q, c, k),
                }
                for k in SEARCH_HORIZONS
            }
            for c in (0.0, 0.09)
        }
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=120)
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "all_future_gap.json")
    args = parser.parse_args()

    record = measure(args.depth, not args.no_search)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("qbar %.12f, norm-only radius factor %.4f"
          % (record["qbar"], record["norm_only_radius_factor"]))
    for c in ANGLES:
        row = record["per_angle"][str(c)]
        print("  c=%.2f  sup_k b_k %.4f at k=%d  endpoint %.4f  "
              "best gain %.3fx  tail crossing at K=%s"
              % (c, row["rotation_supremum"], row["argmax_horizon"],
                 row["endpoint_support"], row["best_possible_gain"],
                 row["tail_crossing_depth"]))
    if "extremal_check" in record:
        print("  extremal check (search versus rotation):")
        for c, rows in record["extremal_check"].items():
            worst = max(abs(r["feasible_search"] - r["rotation"])
                        for r in rows.values())
            print("    c=%s  horizons %s  largest discrepancy %.2e"
                  % (c, list(rows), worst))


if __name__ == "__main__":
    main()
