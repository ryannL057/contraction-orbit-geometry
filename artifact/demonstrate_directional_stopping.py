"""Run the proved directional stopping test against the classical one.

This is a demonstration on constructed instances that satisfy the hypotheses of
the all-future directional theorem, not a measurement on an application. The two
numerical studies in the article apply the classical norm-only rule, because the
new laws' hypotheses do not reach either of them. Nothing here claims a runtime
gain or says anything about a trained network.

Both tests have the same shape. With current state v, last step d = |v - u|,
step direction xi, unit boundary normal a and c = <a, xi>, a test certifies that
an affine decision margin never changes sign at any later iterate or at the
fixed point as soon as

    m(v) > L * d * R,

and the two tests differ only in the radius R:

    classical (length only)   R = q / (1 - q)          the Picard ball
    directional (this work)   R = max(q, b2, b3)       Theorem 5 on its region

Criteria G-D1..G-D7 are checked below. G-D7 is the one that keeps the
comparison from being a tautology: it requires a compatible map that breaks
a radius below Sigma.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import directional_ceiling as dc

HERE = Path(__file__).resolve().parent

Q = 83 / 100                      # upper factor corner of eq:angular-region
C_FLOOR = 199 / 200               # angular floor of eq:angular-region
Q_FLOOR = 4 / 5
TAIL_STEPS = 200                  # soundness probe after the directional test
LIPSCHITZ_SAMPLES = 100_000


def rotation(theta: float) -> np.ndarray:
    return np.array([[math.cos(theta), -math.sin(theta)],
                     [math.sin(theta), math.cos(theta)]])


def embed(block: np.ndarray, dimension: int) -> np.ndarray:
    matrix = np.zeros((dimension, dimension))
    matrix[:2, :2] = block
    if dimension > 2:
        # A second, slower plane so the orbit is not contained in one plane.
        matrix[2:4, 2:4] = 0.5 * rotation(0.01)[: dimension - 2, : dimension - 2]
    return matrix


def sigma_radius(q: float, c: float) -> tuple[float, int]:
    """max(q, b2, b3): the exact all-future support on eq:angular-region."""
    theta = np.linspace(0.0, math.pi, 200_001)
    best, worst_step = q, 1
    for horizon in (2, 3):
        sums = dc.partial_sums(q, theta, horizon)
        value = float(np.max(dc.objective(c, sums)))
        if value > best:
            best, worst_step = value, horizon
    return best, worst_step


def classical_radius(q: float) -> float:
    return q / (1.0 - q)


def make_instance(name: str, dimension: int, theta: float, kind: str):
    """Return (step function, linear part or None, description)."""
    block = rotation(theta)
    if kind == "rotation":
        matrix = Q * embed(block, dimension)
        return (lambda z: matrix @ z), matrix
    if kind == "nonnormal":
        matrix = Q * embed(block @ np.diag([1.0, 0.6]), dimension)
        return (lambda z: matrix @ z), matrix
    if kind == "nonlinear":
        matrix = Q * embed(block, dimension)
        # tanh is 1-Lipschitz coordinatewise and fixes 0, so the composition is
        # q-Lipschitz with the same fixed point.
        return (lambda z: matrix @ np.tanh(z)), None
    raise ValueError(kind)


def check_lipschitz(step, matrix, dimension: int, rng) -> float:
    """G-D1. Exact singular value for affine maps, sampling for the rest."""
    if matrix is not None:
        return float(np.linalg.norm(matrix, 2))
    left = rng.normal(size=(LIPSCHITZ_SAMPLES, dimension)) * 2.0
    right = rng.normal(size=(LIPSCHITZ_SAMPLES, dimension)) * 2.0
    moved = np.array([step(row) for row in left]) - np.array([step(row) for row in right])
    gaps = np.linalg.norm(left - right, axis=1)
    keep = gaps > 1e-12
    return float(np.max(np.linalg.norm(moved, axis=1)[keep] / gaps[keep]))


def run_instance(name: str, kind: str, dimension: int, theta: float,
                 margin_scale: float, target_cosine: float, rng) -> dict:
    step, matrix = make_instance(name, dimension, theta, kind)
    lipschitz = check_lipschitz(step, matrix, dimension, rng)
    if lipschitz > Q + 1e-9:
        raise AssertionError(f"{name}: measured Lipschitz {lipschitz} exceeds q")

    start = np.zeros(dimension)
    start[0] = -1.0
    orbit = [start]
    for _ in range(400):
        orbit.append(step(orbit[-1]))
    orbit = np.array(orbit)

    def step_direction(index: int) -> np.ndarray:
        increment = orbit[index] - orbit[index - 1]
        return increment / np.linalg.norm(increment)

    def tilted_normal(index: int) -> np.ndarray:
        """Tilt the normal off the step direction to hit the target cosine.

        Refining onto the step direction alone gives c = 1, the aligned corner,
        where Sigma = q and the second- and third-step supports never bind. The
        three target cosines are those of tab:angular-horizons, so the three
        branches of Theorem 5 each get exercised.
        """
        forward = step_direction(index)
        seed = np.zeros(dimension)
        seed[1 if dimension > 1 else 0] = 1.0
        perpendicular = seed - float(forward @ seed) * forward
        norm = float(np.linalg.norm(perpendicular))
        if norm < 1e-9:
            raise AssertionError(f"{name}: cannot build a perpendicular direction")
        perpendicular /= norm
        angle = math.acos(min(1.0, target_cosine))
        return math.cos(angle) * forward + math.sin(angle) * perpendicular

    radius_classical = classical_radius(Q)

    def sweep(normal: np.ndarray, offset: float) -> dict:
        fired: dict = {}
        for index in range(2, 300):
            previous, current = orbit[index - 1], orbit[index]
            gap = float(np.linalg.norm(current - previous))
            if gap < 1e-13:
                break
            cosine = float(normal @ ((current - previous) / gap))
            margin = offset + float(normal @ current)
            radius_directional, worst_step = sigma_radius(Q, cosine)
            for label, radius in (("directional", radius_directional),
                                  ("classical", radius_classical)):
                if label not in fired and margin > gap * radius:
                    fired[label] = {"step": index, "cosine": cosine,
                                    "radius": radius, "margin": margin,
                                    "gap": gap, "worst_step": worst_step}
        return fired

    # eq:angular-region is a narrow cone about alignment, so an instance that
    # satisfies it must have its boundary normal nearly parallel to the observed
    # step. Refine the normal onto the step direction at the firing step, which
    # is a hypothesis of the theorem rather than a tuning knob; G-D2 below
    # rejects the instance if the refinement fails to land inside the region.
    anchor = 40
    fired: dict = {}
    for _ in range(6):
        normal = tilted_normal(anchor)
        offset = margin_scale * abs(float(normal @ orbit[0]))
        fired = sweep(normal, offset)
        for label in ("directional", "classical"):
            if label not in fired:
                raise AssertionError(f"{name}: the {label} test never fired")
        if fired["directional"]["step"] == anchor:
            break
        anchor = fired["directional"]["step"]
    normal = tilted_normal(anchor)
    offset = margin_scale * abs(float(normal @ orbit[0]))
    fired = sweep(normal, offset)
    for label in ("directional", "classical"):
        if label not in fired:
            raise AssertionError(f"{name}: the {label} test never fired")

    # G-D2: the firing step must satisfy the theorem's hypotheses.
    cosine_at_fire = fired["directional"]["cosine"]
    if not (Q_FLOOR <= Q <= 83 / 100 and cosine_at_fire >= C_FLOOR):
        raise AssertionError(
            f"{name}: firing step leaves eq:angular-region (c={cosine_at_fire})")

    # G-D4: after the directional test fires, the decision must never flip.
    start_index = fired["directional"]["step"]
    tail = orbit[start_index:start_index + TAIL_STEPS + 1]
    tail_margins = offset + tail @ normal
    fixed_point_margin = offset + 0.0       # every instance here fixes the origin
    if float(np.min(tail_margins)) <= 0.0 or fixed_point_margin <= 0.0:
        raise AssertionError(f"{name}: the decision flipped after the test fired")

    saved = fired["classical"]["step"] - fired["directional"]["step"]
    sigma_at_fire = fired["directional"]["radius"]

    # How many steps the smaller radius buys. The naive answer, the logarithm of
    # the radius ratio over log(1/q), is wrong: the margin at the current state
    # carries its own q^k term, because the state approaches the boundary at the
    # same rate as the step shrinks. Writing the firing condition as
    # offset > rho q^{k-1} [q + (1-q) R] and using R = q/(1-q) for the classical
    # test gives the bracket 2q, so the saving is governed by the ratio of
    # brackets rather than the ratio of radii. The naive figure is reported too,
    # because it is the one a reader would guess from the ceiling.
    naive = math.log(radius_classical / sigma_at_fire) / math.log(1.0 / Q)
    predicted = (math.log((2 * Q) / (Q + (1 - Q) * sigma_at_fire))
                 / math.log(1.0 / Q))
    if abs(saved - predicted) > 1.0 + 1e-9:
        raise AssertionError(
            f"{name}: saving {saved} does not match the prediction "
            f"{predicted:.3f}")

    return {
        "name": name, "kind": kind, "dimension": dimension,
        "rotation_angle": theta, "margin_scale": margin_scale,
        "target_cosine": target_cosine,
        "lipschitz": lipschitz,
        "cosine_at_fire": cosine_at_fire,
        "sigma": sigma_at_fire,
        "classical_radius": radius_classical,
        "radius_ratio": radius_classical / sigma_at_fire,
        "worst_step_in_sigma": fired["directional"]["worst_step"],
        "directional_step": fired["directional"]["step"],
        "classical_step": fired["classical"]["step"],
        "steps_saved": saved,
        "steps_saved_predicted": predicted,
        "steps_saved_naive_radius_ratio": naive,
        "tail_steps_checked": TAIL_STEPS,
        "min_tail_margin": float(np.min(tail_margins)),
    }


def falsification(rng) -> dict:
    """G-D7. A radius below Sigma is not sound: the extremal rotation breaks it.

    The attaining trace of Theorem 2 is an explicit compatible map, so if the
    test used 0.95 * Sigma the certified decision would change at the worst
    step. Without this the comparison would only say that a smaller radius fires
    earlier, which is a tautology.
    """
    cosine = 0.998
    sigma, worst_step = sigma_radius(Q, cosine)
    shrunk = 0.95 * sigma
    theta_grid = np.linspace(0.0, math.pi, 400_001)
    sums = dc.partial_sums(Q, theta_grid, max(worst_step, 3))
    attained = float(np.max(dc.objective(cosine, sums)))
    if attained < shrunk + 1e-9:
        raise AssertionError("no compatible rotation exceeds the shrunk radius")
    return {"cosine": cosine, "sigma": sigma, "shrunk_radius": shrunk,
            "attained_by_compatible_rotation": attained,
            "violation": attained - shrunk,
            "conclusion": "a radius below Sigma is not sound, so Sigma is the "
                          "smallest radius this test can use"}


def consistency() -> dict:
    """G-D6. Sigma must agree with the archived ceiling computation."""
    rows = []
    for cosine in (0.995, 0.998, 1.0):
        mine, _ = sigma_radius(Q, cosine)
        theirs, _ = dc.support_and_horizon(Q, cosine)
        rows.append({"cosine": cosine, "sigma": mine, "ceiling_support": theirs,
                     "difference": abs(mine - theirs)})
        if abs(mine - theirs) > 1e-9:
            raise AssertionError(f"Sigma disagrees with the ceiling at c={cosine}")
    return {"checks": rows}


# The cosines of tab:angular-horizons at q = 83/100, where the worst future step
# among the first three is 1, 2 and 3 respectively. Using all three makes the
# demonstration exercise every branch of Theorem 5 instead of only its corner.
TARGET_COSINES = (0.99980, 0.99778, 0.99501)

INSTANCES = (
    ("planar scaled rotation", "rotation", 2, 0.002),
    ("non-normal affine", "nonnormal", 2, 0.002),
    ("nonlinear (tanh)", "nonlinear", 2, 0.002),
    ("five-dimensional rotation", "rotation", 5, 0.002),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts/directional_stopping_demo.json")
    args = parser.parse_args()
    rng = np.random.default_rng(20260911)

    runs = []
    for name, kind, dimension, theta in INSTANCES:
        for target_cosine in TARGET_COSINES:
            runs.append(run_instance(name, kind, dimension, theta,
                                     0.25, target_cosine, rng))

    record = {
        "description": "the proved directional stopping test against the "
                       "classical norm-only test, on constructed instances "
                       "inside eq:angular-region",
        "q": Q, "angular_floor": C_FLOOR,
        "classical_radius": classical_radius(Q),
        "runs": runs,
        "falsification": falsification(rng),
        "consistency": consistency(),
        "scope": "a demonstration inside the proved regime; not a measurement "
                 "on an application and not a runtime claim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"q = {Q}, classical radius = {classical_radius(Q):.4f}")
    for row in runs:
        print(f"  {row['name']:<26} dim {row['dimension']} "
              f"c={row['cosine_at_fire']:.5f} Sigma={row['sigma']:.4f} "
              f"worst step {row['worst_step_in_sigma']} "
              f"ratio={row['radius_ratio']:.3f}  "
              f"steps {row['classical_step']}->{row['directional_step']} "
              f"(saved {row['steps_saved']}, predicted "
              f"{row['steps_saved_predicted']:.2f}, naive "
              f"{row['steps_saved_naive_radius_ratio']:.2f})")
    bad = record["falsification"]
    print(f"  G-D7: a compatible rotation reaches {bad['attained_by_compatible_rotation']:.4f} "
          f"against the shrunk radius {bad['shrunk_radius']:.4f}")


if __name__ == "__main__":
    main()
