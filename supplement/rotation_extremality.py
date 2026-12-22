"""Where the scaled-rotation family is extremal, and where it is not.

Every b_k(q, c) is attained by an explicit planar scaled rotation, so it is a
proved lower bound on the directional support at horizon k. Whether it is the
support -- that is, whether the rotation family is extremal -- is proved here
only at the second and third steps in their stated factor ranges.

This module tests the question numerically on both sides.

*   Kirszbraun makes the pairwise Lipschitz inequalities necessary and
    sufficient, so any configuration satisfying them is realised by a
    compatible map. A configuration whose objective exceeds b_k is therefore a
    refutation, not an artefact. Kirszbraun needs exact feasibility, so the
    search runs at a slightly tightened factor and the reported slack is
    measured at the stated one; it is positive rather than at the solver's
    tolerance.
*   At a large factor the search never exceeds the rotation value; at a
    moderate one it does, and the exceeding configuration is not planar, so no
    scaled rotation can attain it.

The counterexample bounds the conjecture: extremality is a large-factor
phenomenon, not a general one.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent


def rotation_value(q: float, c: float, k: int, samples: int = 800001) -> float:
    angle = np.linspace(0.0, math.pi, samples)
    z = q*np.exp(1j*angle)
    partial = sum(z**j for j in range(1, k + 1))
    sine = math.sqrt(max(0.0, 1 - c*c))
    return float(np.max(-c*partial.real + sine*partial.imag))


def margins(q: float, k: int, flat: np.ndarray) -> np.ndarray:
    """Pairwise Lipschitz slacks at factor q of the orbit encoded by flat.

    The orbit is F(-xi) = 0, F(0) = x_1, ..., F(x_{k-1}) = x_k. A slack is
    nonnegative exactly when that pair respects the factor.
    """
    dimension = k + 2
    step = np.zeros(dimension)
    step[0] = 1.0
    states = [np.zeros(dimension)] + list(flat.reshape(k, dimension))
    left = [-step] + states[:-1]
    right = [np.zeros(dimension)] + states[1:]
    return np.array([q*q*np.dot(left[i] - left[j], left[i] - left[j])
                     - np.dot(right[i] - right[j], right[i] - right[j])
                     for i in range(k + 1) for j in range(i + 1, k + 1)])


def search(q: float, c: float, k: int, restarts: int = 80,
           seed: int = 0) -> tuple[float, np.ndarray | None, float]:
    dimension = k + 2
    normal = np.zeros(dimension)
    normal[0] = c
    normal[1] = math.sqrt(max(0.0, 1 - c*c))

    def constraints(flat):
        return margins(q, k, flat)

    def objective(flat):
        return float(np.dot(normal, flat.reshape(k, dimension)[k - 1]))

    best, best_flat, worst = -math.inf, None, 0.0
    for trial in range(restarts):
        start = np.random.default_rng(seed + trial).normal(scale=0.3,
                                                           size=k*dimension)
        found = minimize(objective, start, method="SLSQP",
                         constraints=[{"type": "ineq", "fun": constraints}],
                         options={"maxiter": 3000, "ftol": 1e-14})
        violation = float(np.min(constraints(found.x)))
        if violation > -1e-11 and -found.fun > best:
            best, best_flat, worst = -found.fun, found.x, violation
    return best, best_flat, worst


COUNTEREXAMPLE = {"q": 0.55, "c": 0.7, "k": 5}
AGREEMENTS = ({"q": 0.902921159332, "c": 0.09, "k": 6},
              {"q": 0.902921159332, "c": 0.09, "k": 8},
              {"q": 0.85, "c": 0.3, "k": 6})


def entry(q: float, c: float, k: int, restarts: int,
          tighten: float = 1e-7) -> dict:
    """Attain the value with a configuration that is feasible at q itself.

    Searching at the tightened factor q(1-tighten) leaves every slack at q
    larger by about 2 q^2 tighten times a squared input distance, which is
    orders of magnitude above the tolerance the solver works to. Kirszbraun
    therefore applies to the configuration as returned, not to a nearby one,
    and the objective gives up only O(tighten).
    """
    rotation = rotation_value(q, c, k)
    attained, flat, _ = search(q*(1 - tighten), c, k, restarts=restarts)
    violation = float(np.min(margins(q, k, flat))) if flat is not None else 0.0
    record = {"q": q, "c": c, "k": k, "rotation_value": rotation,
              "attained": attained,
              "excess_percent": 100*(attained/rotation - 1),
              "search_factor": q*(1 - tighten),
              "feasible_at_q": bool(flat is not None and violation >= 0.0),
              "worst_constraint": violation}
    if flat is not None:
        dimension = k + 2
        step = np.zeros(dimension); step[0] = 1.0
        normal = np.zeros(dimension)
        normal[0] = c
        normal[1] = math.sqrt(max(0.0, 1 - c*c))
        stack = np.vstack([step, normal, flat.reshape(k, dimension)])
        record["affine_rank"] = int(np.linalg.matrix_rank(stack, tol=1e-7))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restarts", type=int, default=120)
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "rotation_extremality.json")
    args = parser.parse_args()

    record = {
        "description": "numerical test of whether the scaled-rotation family "
                       "is extremal for the directional support",
        "counterexample": entry(restarts=args.restarts, **COUNTEREXAMPLE),
        "agreements": [entry(restarts=max(40, args.restarts//2), **case)
                       for case in AGREEMENTS],
        "scope": "search values are attained, hence proved lower bounds; the "
                 "agreements are evidence, not proof, of extremality",
    }
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    row = record["counterexample"]
    print("counterexample: q=%.2f c=%.2f k=%d" % (row["q"], row["c"], row["k"]))
    print("   rotation %.9f, attained %.9f, excess %.3f%%"
          % (row["rotation_value"], row["attained"], row["excess_percent"]))
    print("   worst slack at q %.2e (must be >= 0), affine rank %d "
          "(planar would be 2)"
          % (row["worst_constraint"], row["affine_rank"]))
    for row in record["agreements"]:
        print("agreement: q=%.6f c=%.2f k=%d excess %+.4f%%"
              % (row["q"], row["c"], row["k"], row["excess_percent"]))


if __name__ == "__main__":
    main()
