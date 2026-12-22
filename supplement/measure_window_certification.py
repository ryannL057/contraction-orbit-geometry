"""Finite-window decision test (13) on the released monDEQ trajectories.

At every damped Picard state v = z_s with predecessor u = z_{s-1}, the exact
H-step test of Section 6 certifies the current winner for the next H iterates
of every map compatible with the observed transition and the certified factor
qbar when, for every competing class j,

    m_j(v) > L_j d B_H(qbar, c_j),      c_j = (m_j(v) - m_j(u)) / (L_j d),

where B_H = max_{k <= H} b_k. The classical comparator for the same window
replaces B_H by qbar + ... + qbar^H. Theorem 2 makes B_2 exact for q >= 1/2
and B_3 exact for q >= 4/5, for every cosine c; qbar = 0.902921159332 meets
both conditions.

The cosine is evaluated as <a, (v - u)/d> from the decoder rows. The cached-score
identity c = (m(v) - m(u))/(L d) gives the same value in exact arithmetic but
cancels catastrophically once d is tiny; the run records how many verdicts it
would change. Cosine statistics use states with d > MOVING_FLOOR.

b_2 and b_3 are evaluated from the closed-form parameterizations (A1) and
(A2) of Appendix A.1 by bisection in the parameter t, then raised by
UPWARD_SLACK so that rounding cannot make a test accept. The run reproduces
the archived trajectories (same checkpoint, damping, test set and horizon)
and checks them against mondeq_mnist10k_traces.npz. States and margins use
ordinary fp64 arithmetic, as in the other monDEQ studies: qbar is enclosed,
the floating-point trajectory is not certified.

The record compares certification rates only. It measures no runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
QBAR = 0.902921159332
HORIZON = 300
WINDOWS = (2, 3)
UPWARD_SLACK = 1e-9
MOVING_FLOOR = 1e-13      # same floor as measure_decision_angle.py for cosine statistics
C_BINS = (-1.0, -0.5, -0.1, 0.1, 0.5, 1.0)


# --------------------------------------------------------------------------
# Closed-form rotation supports (Appendix A.1), vectorized over c
# --------------------------------------------------------------------------

def _bisect_decreasing(func, lower: float, upper: float, target: np.ndarray,
                       iterations: int = 80) -> np.ndarray:
    """Solve func(t) = target for a function decreasing on [lower, upper]."""
    lo = np.full(target.shape, lower, dtype=np.float64)
    hi = np.full(target.shape, upper, dtype=np.float64)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        above = func(mid) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def support_two(q: float, c: np.ndarray) -> np.ndarray:
    """b_2(q, c) for q >= 1/2 from (A1); c2 decreases from 1 to -1 on [-1/4, q]."""
    if q < 0.5:
        raise ValueError("the closed form (A1) is the support only for q >= 1/2")
    big_q = q * q
    width = lambda t: q * np.sqrt(4 * big_q + 4 * t + 1)
    angle = lambda t: (2 * big_q - 4 * t * t - t) / width(t)
    c = np.clip(np.asarray(c, dtype=np.float64), -1.0, 1.0)
    t = _bisect_decreasing(angle, -0.25, q, c)
    return big_q * (2 * big_q + 3 * t + 1) / width(t)


def support_three(q: float, c: np.ndarray) -> np.ndarray:
    """b_3(q, c) for q >= 4/5 from (A2); c3 decreases from 1 to -1 on [t0, q]."""
    if q < 0.8:
        raise ValueError("the closed form (A2) is the support only for q >= 4/5")
    big_q = q * q
    t0 = (math.sqrt(9 * big_q - 2) - 1) / 6
    width = lambda t: q * np.sqrt(9 * big_q ** 2 + 12 * big_q * t - 2 * big_q
                                  + 12 * t * t + 4 * t + 1)
    angle = lambda t: (-12 * t ** 3 - 4 * t * t + (9 * big_q - 1) * t
                       + 2 * big_q) / width(t)
    c = np.clip(np.asarray(c, dtype=np.float64), -1.0, 1.0)
    t = _bisect_decreasing(angle, t0, q, c)
    return big_q * (3 * big_q ** 2 + 5 * big_q * t - 2 * big_q
                    + 8 * t * t + 3 * t + 1) / width(t)


def window_support(q: float, c: np.ndarray, horizon: int) -> np.ndarray:
    """B_H(q, c) = max_{k <= H} b_k(q, c), for H in {2, 3}."""
    values = [np.full(np.shape(c), q, dtype=np.float64), support_two(q, c)]
    if horizon == 3:
        values.append(support_three(q, c))
    elif horizon != 2:
        raise ValueError("Theorem 2 gives exact supports for H = 2 and H = 3 only")
    return np.max(np.stack(values), axis=0)


def classical_radius(q: float, horizon: int) -> float:
    return sum(q ** k for k in range(1, horizon + 1))


def check_closed_forms(q: float, samples: int, seed: int = 20260930) -> dict:
    """G-W1: compare the closed forms with the theta-grid scan of phase_boundary."""
    from phase_boundary import supports

    rng = np.random.default_rng(seed)
    cosines = np.concatenate([rng.uniform(-1.0, 1.0, samples),
                              np.array([-1.0, 0.0, 1.0])])
    two = support_two(q, cosines)
    three = support_three(q, cosines)
    worst = 0.0
    for index, c in enumerate(cosines):
        grid = supports(q, float(c), 3)
        worst = max(worst, abs(grid[1] - two[index]), abs(grid[2] - three[index]))
    ceiling_ok = {
        str(h): bool(np.all(window_support(q, cosines, h)
                            <= classical_radius(q, h) + 1e-12))
        for h in WINDOWS
    }
    return {"samples": int(cosines.size), "max_abs_difference_to_theta_grid": worst,
            "window_support_at_most_classical": ceiling_ok, "seed": seed}


# --------------------------------------------------------------------------
# Trajectory evaluation
# --------------------------------------------------------------------------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def first_true(mask: np.ndarray) -> np.ndarray:
    """1-based index of the first True per row; 0 when there is none."""
    hit = mask.any(axis=1)
    return np.where(hit, mask.argmax(axis=1) + 1, 0)


def evaluate(checkpoint: Path, data: Path, traces: Path, images: int) -> dict:
    import torch
    import torch.nn.functional as torch_functional
    from measure_decision_angle import (ALPHA, CHECKPOINT_SHA256, build_operator,
                                        load_images)

    damped, u_weight, u_bias, w_out, b_out, attained = build_operator(checkpoint)
    inputs = load_images(data, images)
    injection = ALPHA * (inputs @ u_weight.T + u_bias)
    decoder = w_out.numpy()
    bias = b_out.numpy()
    pair_norm = np.linalg.norm(decoder[:, None, :] - decoder[None, :, :], axis=-1)
    classes = decoder.shape[0]
    rows = np.arange(images)

    certified = {(h, kind): np.zeros((images, HORIZON), dtype=bool)
                 for h in WINDOWS for kind in ("exact", "classical")}
    increments = np.zeros((images, HORIZON))
    predictions = np.zeros((images, HORIZON), dtype=np.int64)
    edges = np.array(C_BINS)
    bin_pairs = np.zeros(len(C_BINS) - 1, dtype=np.int64)
    bin_exact = {h: np.zeros(len(C_BINS) - 1, dtype=np.int64) for h in WINDOWS}
    bin_classical = {h: np.zeros(len(C_BINS) - 1, dtype=np.int64) for h in WINDOWS}
    ratio_values = {h: [] for h in WINDOWS}
    cached_disagreements = {h: 0 for h in WINDOWS}
    abs_cos_sum, pair_count, max_cos, min_cos = 0.0, 0, -2.0, 2.0

    state = torch.zeros(images, damped.shape[0], dtype=torch.float64)
    previous_logits = state.numpy() @ decoder.T + bias
    previous = state.numpy().copy()
    started = time.perf_counter()
    with torch.no_grad():
        for step in range(1, HORIZON + 1):
            state = torch_functional.relu(state @ damped.T + injection)
            current = state.numpy()
            logits = current @ decoder.T + bias
            winner = logits.argmax(axis=1)
            d = np.linalg.norm(current - previous, axis=1)
            increments[:, step - 1] = d
            predictions[:, step - 1] = winner

            margin_now = logits[rows, winner][:, None] - logits
            margin_before = previous_logits[rows, winner][:, None] - previous_logits
            lipschitz = pair_norm[winner]
            competitor = np.ones((images, classes), dtype=bool)
            competitor[rows, winner] = False
            scale = lipschitz * d[:, None]
            positive = d > 0
            direction = np.zeros_like(current)
            direction[positive] = (current - previous)[positive] / d[positive, None]
            normals = decoder[winner][:, None, :] - decoder[None, :, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                cosine = np.einsum("icn,in->ic", normals, direction) / lipschitz
                cached = np.where(positive[:, None], (margin_now - margin_before) / scale, 0.0)
            cosine = np.clip(np.nan_to_num(cosine), -1.0, 1.0)
            cached = np.clip(np.nan_to_num(cached), -1.0, 1.0)

            moving = d > MOVING_FLOOR
            counted = competitor & moving[:, None]
            pair_c = cosine[counted]
            abs_cos_sum += float(np.abs(pair_c).sum())
            pair_count += int(pair_c.size)
            if pair_c.size:
                max_cos = max(max_cos, float(pair_c.max()))
                min_cos = min(min_cos, float(pair_c.min()))
            which_bin = np.clip(np.searchsorted(edges, pair_c, side="right") - 1,
                                0, len(C_BINS) - 2)
            bin_pairs += np.bincount(which_bin, minlength=len(C_BINS) - 1)

            for h in WINDOWS:
                support = window_support(QBAR, cosine, h) + UPWARD_SLACK
                classical = classical_radius(QBAR, h)
                exact_pair = margin_now > scale * support
                classical_pair = margin_now > scale * classical
                exact_pair[~competitor] = True
                classical_pair[~competitor] = True
                verdict = exact_pair.all(axis=1)
                certified[(h, "exact")][:, step - 1] = verdict
                certified[(h, "classical")][:, step - 1] = classical_pair.all(axis=1)
                cached_pair = margin_now > scale * (window_support(QBAR, cached, h) + UPWARD_SLACK)
                cached_pair[~competitor] = True
                cached_disagreements[h] += int((cached_pair.all(axis=1) != verdict).sum())
                bin_exact[h] += np.bincount(which_bin, weights=exact_pair[counted].astype(np.float64),
                                            minlength=len(C_BINS) - 1).astype(np.int64)
                bin_classical[h] += np.bincount(which_bin, weights=classical_pair[counted].astype(np.float64),
                                                minlength=len(C_BINS) - 1).astype(np.int64)
                ratio_values[h].append(classical / window_support(QBAR, pair_c, h))

            previous, previous_logits = current.copy(), logits
    seconds = time.perf_counter() - started

    archive = np.load(traces)
    archived_d = archive["d"][:images]
    archived_prediction = archive["prediction"][:images]
    absolute_gap = float(np.max(np.abs(increments - archived_d)))
    moving_entries = archived_d >= 1e-10
    relative_gap = float(np.max(np.abs(increments - archived_d)[moving_entries]
                                / archived_d[moving_entries]))
    prediction_match = bool(np.array_equal(predictions, archived_prediction))

    results = {}
    for h in WINDOWS:
        record = {}
        firsts = {}
        for kind in ("exact", "classical"):
            mask = certified[(h, kind)]
            first = first_true(mask)
            firsts[kind] = first
            accepted = first > 0
            violations = 0
            checked = 0
            for step in range(1, HORIZON - h + 1):
                hold = mask[:, step - 1]
                if not hold.any():
                    continue
                future = predictions[hold, step:step + h]
                violations += int((future != predictions[hold, step - 1][:, None]).any(axis=1).sum())
                checked += int(hold.sum())
            record[kind] = {
                "images_certified_at_least_once": int(accepted.sum()),
                "first_step_mean": float(first[accepted].mean()),
                "first_step_median": float(np.median(first[accepted])),
                "first_step_quantiles_10_90": [float(np.quantile(first[accepted], 0.1)),
                                               float(np.quantile(first[accepted], 0.9))],
                "certified_state_fraction": float(mask.mean()),
                "certified_states": int(mask.sum()),
                "soundness_checked_states": checked,
                "soundness_violations": violations,
            }
        both = (firsts["exact"] > 0) & (firsts["classical"] > 0)
        gain = firsts["classical"][both] - firsts["exact"][both]
        record["exact_only_states"] = int((certified[(h, "exact")]
                                           & ~certified[(h, "classical")]).sum())
        record["classical_only_states"] = int((certified[(h, "classical")]
                                               & ~certified[(h, "exact")]).sum())
        record["first_step_gain"] = {
            "images_earlier": int((gain > 0).sum()),
            "images_equal": int((gain == 0).sum()),
            "images_later": int((gain < 0).sum()),
            "mean_steps_saved": float(gain.mean()),
            "max_steps_saved": int(gain.max()),
        }
        ratios = np.concatenate(ratio_values[h])
        record["classical_to_exact_radius_ratio_moving_pairs"] = {
            "min": float(ratios.min()), "median": float(np.median(ratios)),
            "max": float(ratios.max()), "pairs": int(ratios.size)}
        record["verdicts_changed_by_cached_score_cosine"] = cached_disagreements[h]
        record["pairwise_by_cosine_bin"] = [
            {"bin": [C_BINS[i], C_BINS[i + 1]], "pairs": int(bin_pairs[i]),
             "exact_certified_share": float(bin_exact[h][i] / max(bin_pairs[i], 1)),
             "classical_certified_share": float(bin_classical[h][i] / max(bin_pairs[i], 1))}
            for i in range(len(C_BINS) - 1)]
        record["classical_radius_factor"] = classical_radius(QBAR, h)
        results[str(h)] = record

    return {
        "description": "exact finite-window test (13) versus the classical window "
                       "comparator on the released monDEQ trajectories",
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_sha256_observed": sha256(checkpoint),
        "alpha": ALPHA,
        "qbar": QBAR,
        "attained_spectral_norm": attained,
        "images": images,
        "horizon": HORIZON,
        "windows": list(WINDOWS),
        "upward_slack": UPWARD_SLACK,
        "state_convention": "state v = z_s at step s >= 1, u = z_{s-1}, z_0 = 0",
        "trajectory_consistency": {
            "archive": traces.name,
            "archive_sha256": sha256(traces),
            "max_absolute_increment_gap": absolute_gap,
            "max_relative_increment_gap_where_archived_d_at_least_1e-10": relative_gap,
            "predictions_identical": prediction_match,
        },
        "cosines": {"pairs_with_d_above_floor": pair_count, "moving_floor": MOVING_FLOOR,
                    "mean_abs": abs_cos_sum / max(pair_count, 1),
                    "max": max_cos, "min": min_cos},
        "results": results,
        "evaluation_seconds": seconds,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__},
        "scope": "certification rates under fp64 execution; qbar is enclosed, the "
                 "floating-point trajectory is not certified; no runtime is measured",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=10000)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--traces", type=Path,
                        default=HERE / "artifacts" / "mondeq_mnist10k_traces.npz")
    parser.add_argument("--closed-form-samples", type=int, default=20000)
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "mondeq_window_certification.json")
    args = parser.parse_args()

    record = {"closed_form_check": check_closed_forms(QBAR, args.closed_form_samples)}
    record.update(evaluate(args.checkpoint, args.data, args.traces, args.images))
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    check = record["closed_form_check"]
    print("closed forms vs theta grid: max |difference| %.3e over %d cosines"
          % (check["max_abs_difference_to_theta_grid"], check["samples"]))
    consistency = record["trajectory_consistency"]
    print("trajectory: max absolute increment gap %.3e, max relative gap (d >= 1e-10) %.3e, "
          "predictions identical %s"
          % (consistency["max_absolute_increment_gap"],
             consistency["max_relative_increment_gap_where_archived_d_at_least_1e-10"],
             consistency["predictions_identical"]))
    for h in WINDOWS:
        row = record["results"][str(h)]
        for kind in ("exact", "classical"):
            item = row[kind]
            print("H=%d %-9s first step mean %.3f median %.1f, certified states %.4f, "
                  "violations %d/%d" % (h, kind, item["first_step_mean"],
                                         item["first_step_median"],
                                         item["certified_state_fraction"],
                                         item["soundness_violations"],
                                         item["soundness_checked_states"]))
        print("H=%d exact-only states %d, classical-only states %d, mean steps saved %.3f"
              % (h, row["exact_only_states"], row["classical_only_states"],
                 row["first_step_gain"]["mean_steps_saved"]))


if __name__ == "__main__":
    main()
