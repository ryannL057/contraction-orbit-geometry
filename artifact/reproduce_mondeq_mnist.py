"""Reproduce the operator-enclosed monDEQ/MNIST study.

The script encloses the stored operator before inspecting any trajectory. It
then evaluates prespecified baselines and two relative-increment baselines
calibrated on data disjoint from the test set. All trajectory scalars use
ordinary fp64 arithmetic, so this experiment is not an executable certificate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as torch_functional

from spectral_enclosure import (
    SpectralUpperEnclosure,
    rayleigh_lower,
    sigma_max_enclosure,
)


HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[1]
CHECKPOINT_SHA256 = "3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2"
SCHEMA_VERSION = 4
ABSOLUTE_THRESHOLDS = (1e-2, 1e-3, 1e-4)
CHECKPOINT_RELATIVE_THRESHOLD = 1e-5
ALPHA_GRID = np.linspace(0.02, 1.0, 197)
PR_ALPHA = 1.0
PR_MAX_ITER = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10_000,
        help="number of canonical MNIST test images to evaluate",
    )
    parser.add_argument(
        "--n-calibration",
        type=int,
        default=10_000,
        help="number of MNIST training images reserved for baseline calibration",
    )
    parser.add_argument(
        "--calibration-start",
        type=int,
        default=50_000,
        help="zero-based index of the first calibration image",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="batch size for trajectory evaluation and timing",
    )
    parser.add_argument(
        "--m",
        type=float,
        default=1.0,
        help="operator parameter m used in the released monDEQ construction",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=60,
        help="largest Picard iteration eligible for an early stop",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=300,
        help="number of Picard iterations retained for the trajectory audit",
    )
    parser.add_argument(
        "--timing-warmups",
        type=int,
        default=2,
        help="untimed warm-up rounds for setup and online timing",
    )
    parser.add_argument(
        "--timing-repeats",
        type=int,
        default=10,
        help="timed rounds retained for each timing summary",
    )
    parser.add_argument(
        "--skip-timing",
        action="store_true",
        help="run each setup stage once and omit online timing",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPOSITORY_ROOT / "monotone_op_net/mnist_fc_model_trained.pt",
        help="path to the released fully connected monDEQ checkpoint",
    )
    parser.add_argument(
        "--mnist-root",
        type=Path,
        default=REPOSITORY_ROOT / "data_mnist",
        help="directory containing the torchvision MNIST data",
    )
    parser.add_argument(
        "--download-mnist",
        action="store_true",
        help="let torchvision download MNIST when it is missing",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "artifacts/mondeq_mnist10k.json",
        help="path for the archived run record",
    )
    parser.add_argument(
        "--alpha-grid-out",
        type=Path,
        default=HERE / "artifacts/mondeq_alpha_grid.csv",
        help="path for the complete damping-grid record",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def quantiles(values: np.ndarray) -> dict[str, float]:
    levels = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
    names = ("min", "p10", "p25", "median", "p75", "p90", "p95", "p99", "max")
    result = {name: float(np.quantile(values, level)) for name, level in zip(names, levels)}
    result["mean"] = float(np.mean(values))
    return result


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def load_split(root: Path, train: bool, start: int, count: int, download: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision import datasets, transforms

    dataset = datasets.MNIST(
        root.expanduser(),
        train=train,
        download=download,
        transform=transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        ),
    )
    if start < 0 or start + count > len(dataset):
        raise ValueError(f"requested [{start}, {start + count}) from split of size {len(dataset)}")
    inputs = torch.stack([dataset[index][0].reshape(-1) for index in range(start, start + count)]).double()
    labels = torch.tensor([dataset[index][1] for index in range(start, start + count)])
    return inputs, labels


def first_below(trace: np.ndarray, threshold: float, budget: int) -> np.ndarray:
    mask = trace[:, :budget] < threshold
    mask[:, 0] = False
    hit = mask.any(axis=1)
    result = np.full(trace.shape[0], -1, dtype=np.int64)
    result[hit] = mask[hit].argmax(axis=1) + 1
    return result


def stable_prediction_steps(predictions: np.ndarray, run_length: int, budget: int) -> np.ndarray:
    result = np.full(predictions.shape[0], -1, dtype=np.int64)
    streak = np.ones(predictions.shape[0], dtype=np.int64)
    for index in range(1, budget):
        streak = np.where(predictions[:, index] == predictions[:, index - 1], streak + 1, 1)
        hit = (result < 0) & (streak >= run_length)
        result[hit] = index + 1
    return result


def later_change_count(steps: np.ndarray, changed: np.ndarray) -> int:
    hit = steps > 0
    indices = np.flatnonzero(hit)
    return int(changed[indices, steps[hit] - 1].sum())


def future_change_mask(predictions: np.ndarray) -> np.ndarray:
    """Mark each prediction that differs from at least one later prediction."""
    if predictions.ndim != 2 or predictions.shape[1] < 1:
        raise ValueError("predictions must have shape (instances, positive horizon)")
    changed = np.zeros_like(predictions, dtype=bool)
    for step_index in range(predictions.shape[1] - 2, -1, -1):
        changed[:, step_index] = (
            (predictions[:, step_index + 1] != predictions[:, step_index])
            | changed[:, step_index + 1]
        )
    return changed


def summarise_rule(steps: np.ndarray, changed: np.ndarray, predictions: np.ndarray, labels: np.ndarray) -> dict:
    hit = steps > 0
    indices = np.flatnonzero(hit)
    released_steps = steps[hit]
    accuracy = None
    if hit.any():
        stopped_predictions = predictions[indices, released_steps - 1]
        accuracy = float((stopped_predictions == labels[indices]).mean())
    return {
        "coverage": float(hit.mean()),
        "n_released": int(hit.sum()),
        "mean": float(released_steps.mean()) if hit.any() else None,
        "median": float(np.median(released_steps)) if hit.any() else None,
        "p90": float(np.quantile(released_steps, 0.90)) if hit.any() else None,
        "p99": float(np.quantile(released_steps, 0.99)) if hit.any() else None,
        "max": int(released_steps.max()) if hit.any() else None,
        "later_changed": later_change_count(steps, changed),
        "accuracy_at_stop": accuracy,
    }


def summarise_candidate_rule(
    steps: np.ndarray,
    stopped_predictions: np.ndarray,
    labels: np.ndarray,
    reference_predictions: np.ndarray,
) -> dict:
    """Summarise candidate stops against the common step-300 predictions."""
    hit = steps > 0
    released_steps = steps[hit]
    return {
        "coverage": float(hit.mean()),
        "n_released": int(hit.sum()),
        "mean": float(released_steps.mean()) if hit.any() else None,
        "median": float(np.median(released_steps)) if hit.any() else None,
        "p90": float(np.quantile(released_steps, 0.90)) if hit.any() else None,
        "p99": float(np.quantile(released_steps, 0.99)) if hit.any() else None,
        "max": int(released_steps.max()) if hit.any() else None,
        "step_300_reference_differences": int(
            (stopped_predictions[hit] != reference_predictions[hit]).sum()
        ),
        "accuracy_at_stop": float(
            (stopped_predictions[hit] == labels[hit]).mean()
        ) if hit.any() else None,
    }


def tune_relative_thresholds(relative: np.ndarray, changed: np.ndarray, cert_steps: np.ndarray, budget: int) -> dict:
    finite = relative[:, 1:budget]
    positive = finite[np.isfinite(finite) & (finite > 0)]
    candidates = np.unique(np.nextafter(np.quantile(positive, np.linspace(0, 1, 1025)), np.inf))

    zero_choice: tuple[tuple[float, float, float], float, np.ndarray] | None = None
    for threshold in candidates:
        steps = first_below(relative, float(threshold), budget)
        if later_change_count(steps, changed) != 0:
            continue
        hit = steps > 0
        coverage = float(hit.mean())
        mean = float(steps[hit].mean()) if hit.any() else float("inf")
        score = (coverage, -mean, float(threshold))
        if zero_choice is None or score > zero_choice[0]:
            zero_choice = (score, float(threshold), steps)
    if zero_choice is None:
        raise RuntimeError("calibration grid contains no zero-flip relative threshold")

    target_mean = float(cert_steps[cert_steps > 0].mean())
    unique_values = np.unique(positive)
    low, high = 0, len(unique_values) - 1
    nearby: set[int] = set()
    while low <= high:
        mid = (low + high) // 2
        threshold = float(np.nextafter(unique_values[mid], np.inf))
        steps = first_below(relative, threshold, budget)
        hit = steps > 0
        mean = float(steps[hit].mean()) if hit.all() else float("inf")
        nearby.update(range(max(0, mid - 2), min(len(unique_values), mid + 3)))
        if mean > target_mean:
            low = mid + 1
        else:
            high = mid - 1
    nearby.update(range(max(0, low - 4), min(len(unique_values), low + 5)))
    matched: tuple[tuple[float, float], float, np.ndarray] | None = None
    for index in nearby:
        threshold = float(np.nextafter(unique_values[index], np.inf))
        steps = first_below(relative, threshold, budget)
        if not (steps > 0).all():
            continue
        mean = float(steps.mean())
        score = (-abs(mean - target_mean), -threshold)
        if matched is None or score > matched[0]:
            matched = (score, threshold, steps)
    if matched is None:
        raise RuntimeError("could not find a full-coverage matched-mean threshold")

    return {
        "candidate_grid": "1025 empirical quantiles of calibration relative increments",
        "zero_flip_selection": "maximise (coverage, -mean stopping index, threshold) among zero-post-stop-change candidates",
        "zero_flip_threshold": zero_choice[1],
        "zero_flip_steps": zero_choice[2],
        "matched_mean_threshold": matched[1],
        "matched_mean_steps": matched[2],
        "matched_mean_selection": "full coverage; minimise absolute difference from calibration operator-enclosed Picard-test mean; ties choose smaller threshold",
        "target_operator_enclosed_picard_test_mean": target_mean,
    }


def evaluate_traces(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    alpha: float,
    damped_operator: torch.Tensor,
    input_weight: torch.Tensor,
    input_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    pair_lipschitz: torch.Tensor,
    radius_factor: float,
    batch_size: int,
    budget: int,
    horizon: int,
    collect_slack: bool,
) -> dict:
    n = inputs.shape[0]
    latent_dim = damped_operator.shape[0]
    chunks: dict[str, list[np.ndarray]] = {
        "cert": [], "d": [], "relative": [], "margin": [], "prediction": [], "changed": []
    }
    slacks: list[float] = []
    tails: list[float] = []
    radii: list[float] = []
    checker_seconds = 0.0
    iteration_seconds = 0.0

    torch.set_grad_enabled(False)
    for batch_start in range(0, n, batch_size):
        batch_end = min(batch_start + batch_size, n)
        batch_inputs = inputs[batch_start:batch_end]
        batch_n = batch_end - batch_start
        injection = alpha * (batch_inputs @ input_weight.T + input_bias)
        state_now = torch.zeros(batch_n, latent_dim, dtype=torch.float64)
        previous_state = state_now.clone()
        cert_steps = torch.full((batch_n,), -1, dtype=torch.long)
        states: list[torch.Tensor] = []
        increments: list[torch.Tensor] = []
        relatives: list[torch.Tensor] = []
        margins: list[torch.Tensor] = []
        predictions: list[torch.Tensor] = []

        for step in range(1, horizon + 1):
            iteration_start = time.perf_counter()
            state_now = torch_functional.relu(state_now @ damped_operator.T + injection)
            logits = state_now @ output_weight.T + output_bias
            prediction = logits.argmax(dim=-1)
            increment = (state_now - previous_state).norm(dim=-1)
            original_relative = increment / (1e-6 + state_now.norm(dim=-1))
            iteration_seconds += time.perf_counter() - iteration_start

            checker_start = time.perf_counter()
            pairwise_margin = logits.unsqueeze(2) - logits.unsqueeze(1)
            winner = prediction
            normalised = pairwise_margin[torch.arange(batch_n), winner, :] / pair_lipschitz[winner, :]
            normalised[torch.arange(batch_n), winner] = float("inf")
            minimum_margin = normalised.min(dim=-1).values
            if step <= budget:
                certified = minimum_margin > radius_factor * increment
                cert_steps[(cert_steps < 0) & certified] = step
            checker_seconds += time.perf_counter() - checker_start

            if collect_slack:
                states.append(state_now.clone())
            increments.append(increment.clone())
            relatives.append(original_relative.clone())
            margins.append(minimum_margin.clone())
            predictions.append(prediction.clone())
            previous_state = state_now

        increment_tensor = torch.stack(increments).T
        relative_tensor = torch.stack(relatives).T
        margin_tensor = torch.stack(margins).T
        prediction_array = torch.stack(predictions).T.numpy()
        expected_shape = (batch_n, horizon)
        if prediction_array.shape != expected_shape or tuple(increment_tensor.shape) != expected_shape:
            raise AssertionError(
                f"trajectory shape drift: predictions={prediction_array.shape}, "
                f"increments={tuple(increment_tensor.shape)}, expected={expected_shape}"
            )
        changed = future_change_mask(prediction_array)

        if collect_slack:
            state_tensor = torch.stack(states)
            for local_index, cert_step_tensor in enumerate(cert_steps):
                cert_step = int(cert_step_tensor)
                if cert_step < 1:
                    continue
                anchor = state_tensor[cert_step - 1, local_index]
                realised_tail = float((state_tensor[cert_step:, local_index] - anchor).norm(dim=-1).max())
                certified_radius = radius_factor * float(increment_tensor[local_index, cert_step - 1])
                tails.append(realised_tail)
                radii.append(certified_radius)
                slacks.append(certified_radius / max(realised_tail, 1e-300))

        chunks["cert"].append(cert_steps.numpy())
        chunks["d"].append(increment_tensor.numpy())
        chunks["relative"].append(relative_tensor.numpy())
        chunks["margin"].append(margin_tensor.numpy())
        chunks["prediction"].append(prediction_array)
        chunks["changed"].append(changed)

    result = {key: np.concatenate(value) for key, value in chunks.items()}
    result.update({
        "labels": labels.numpy(), "checker_seconds": checker_seconds,
        "iteration_seconds": iteration_seconds, "slack": np.asarray(slacks),
        "tail": np.asarray(tails), "radius": np.asarray(radii),
    })
    return result


def peaceman_rachford_step(
    state: torch.Tensor,
    auxiliary: torch.Tensor,
    undamped_bias: torch.Tensor,
    inverse: torch.Tensor,
    alpha: float = PR_ALPHA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one dense step of the released MONPeacemanRachford equations."""
    half_auxiliary = 2 * state - auxiliary
    half_state = (half_auxiliary + alpha * undamped_bias) @ inverse.T
    next_auxiliary = 2 * half_state - half_auxiliary
    return torch_functional.relu(next_auxiliary), next_auxiliary


def evaluate_pr_candidates(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    alpha: float,
    operator: torch.Tensor,
    damped_operator: torch.Tensor,
    pr_inverse: torch.Tensor,
    input_weight: torch.Tensor,
    input_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    pair_lipschitz: torch.Tensor,
    radius_factor: float,
    batch_size: int,
    max_iter: int = PR_MAX_ITER,
) -> dict:
    """Evaluate released PR candidates with the one-step Picard test."""
    n = inputs.shape[0]
    latent_dim = operator.shape[0]
    chunks: dict[str, list[np.ndarray]] = {
        "verifier_steps": [],
        "verifier_predictions": [],
        "relative_steps": [],
        "relative_predictions": [],
    }
    candidate_seconds = 0.0
    verifier_seconds = 0.0

    with torch.no_grad():
        for batch_start in range(0, n, batch_size):
            batch_end = min(batch_start + batch_size, n)
            batch_inputs = inputs[batch_start:batch_end]
            batch_n = batch_end - batch_start
            undamped_bias = batch_inputs @ input_weight.T + input_bias
            damped_bias = alpha * undamped_bias
            state = torch.zeros(batch_n, latent_dim, dtype=torch.float64)
            auxiliary = torch.zeros_like(state)
            verifier_steps = torch.full((batch_n,), -1, dtype=torch.long)
            verifier_predictions = torch.full_like(verifier_steps, -1)
            relative_steps = torch.full_like(verifier_steps, -1)
            relative_predictions = torch.full_like(verifier_steps, -1)

            for step in range(1, max_iter + 1):
                candidate_start = time.perf_counter()
                previous_state = state
                state, auxiliary = peaceman_rachford_step(
                    state, auxiliary, undamped_bias, pr_inverse
                )
                relative = (state - previous_state).norm(dim=-1) / (
                    1e-6 + state.norm(dim=-1)
                )
                relative_hit = (relative_steps < 0) & (
                    relative < CHECKPOINT_RELATIVE_THRESHOLD
                )
                if relative_hit.any():
                    released_state = torch_functional.relu(
                        state[relative_hit] @ operator.T
                        + undamped_bias[relative_hit]
                    )
                    released_logits = (
                        released_state @ output_weight.T + output_bias
                    )
                    relative_predictions[relative_hit] = released_logits.argmax(
                        dim=-1
                    )
                    relative_steps[relative_hit] = step
                candidate_seconds += time.perf_counter() - candidate_start

                verifier_start = time.perf_counter()
                picard_image = torch_functional.relu(
                    state @ damped_operator.T + damped_bias
                )
                increment = (picard_image - state).norm(dim=-1)
                logits = picard_image @ output_weight.T + output_bias
                prediction = logits.argmax(dim=-1)
                pairwise_margin = logits.unsqueeze(2) - logits.unsqueeze(1)
                normalised = (
                    pairwise_margin[
                        torch.arange(batch_n), prediction, :
                    ]
                    / pair_lipschitz[prediction, :]
                )
                normalised[torch.arange(batch_n), prediction] = float("inf")
                verifier_hit = (verifier_steps < 0) & (
                    normalised.min(dim=-1).values
                    > radius_factor * increment
                )
                verifier_steps[verifier_hit] = step
                verifier_predictions[verifier_hit] = prediction[verifier_hit]
                verifier_seconds += time.perf_counter() - verifier_start

                if (verifier_steps > 0).all() and (relative_steps > 0).all():
                    break

            chunks["verifier_steps"].append(verifier_steps.numpy())
            chunks["verifier_predictions"].append(
                verifier_predictions.numpy()
            )
            chunks["relative_steps"].append(relative_steps.numpy())
            chunks["relative_predictions"].append(
                relative_predictions.numpy()
            )

    result = {key: np.concatenate(value) for key, value in chunks.items()}
    result.update(
        {
            "labels": labels.numpy(),
            "candidate_seconds": candidate_seconds,
            "verifier_seconds": verifier_seconds,
        }
    )
    return result


def timed_dynamic_run(
    policy: str,
    inputs: torch.Tensor,
    *,
    threshold: float | None,
    alpha: float,
    operator: torch.Tensor,
    damped_operator: torch.Tensor,
    pr_inverse: torch.Tensor,
    input_weight: torch.Tensor,
    input_bias: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    pair_lipschitz: torch.Tensor,
    radius_factor: float,
    batch_size: int,
    budget: int,
    horizon: int,
) -> float:
    start = time.perf_counter()
    latent_dim = damped_operator.shape[0]

    if policy in {"pr_verifier", "pr_relative"}:
        with torch.no_grad():
            for batch_start in range(0, inputs.shape[0], batch_size):
                active_inputs = inputs[
                    batch_start:min(batch_start + batch_size, inputs.shape[0])
                ]
                undamped_bias = active_inputs @ input_weight.T + input_bias
                damped_bias = alpha * undamped_bias
                state = torch.zeros(
                    active_inputs.shape[0], latent_dim, dtype=torch.float64
                )
                auxiliary = torch.zeros_like(state)
                for step in range(1, PR_MAX_ITER + 1):
                    previous_state = state
                    state, auxiliary = peaceman_rachford_step(
                        state, auxiliary, undamped_bias, pr_inverse
                    )
                    if policy == "pr_relative":
                        relative = (state - previous_state).norm(dim=-1) / (
                            1e-6 + state.norm(dim=-1)
                        )
                        hit = relative < CHECKPOINT_RELATIVE_THRESHOLD
                        if hit.any():
                            released_state = torch_functional.relu(
                                state[hit] @ operator.T + undamped_bias[hit]
                            )
                            _ = released_state @ output_weight.T + output_bias
                    else:
                        picard_image = torch_functional.relu(
                            state @ damped_operator.T + damped_bias
                        )
                        increment = (picard_image - state).norm(dim=-1)
                        logits = picard_image @ output_weight.T + output_bias
                        prediction = logits.argmax(dim=-1)
                        pairwise_margin = (
                            logits.unsqueeze(2) - logits.unsqueeze(1)
                        )
                        normalised = (
                            pairwise_margin[
                                torch.arange(state.shape[0]), prediction, :
                            ]
                            / pair_lipschitz[prediction, :]
                        )
                        normalised[
                            torch.arange(state.shape[0]), prediction
                        ] = float("inf")
                        hit = (
                            normalised.min(dim=-1).values
                            > radius_factor * increment
                        )

                    if step == PR_MAX_ITER:
                        hit[:] = True
                    keep = ~hit
                    if not keep.any():
                        break
                    state = state[keep]
                    auxiliary = auxiliary[keep]
                    undamped_bias = undamped_bias[keep]
                    damped_bias = damped_bias[keep]
        return time.perf_counter() - start

    with torch.no_grad():
        for batch_start in range(0, inputs.shape[0], batch_size):
            active_inputs = inputs[batch_start:min(batch_start + batch_size, inputs.shape[0])]
            injection = alpha * (active_inputs @ input_weight.T + input_bias)
            state_now = torch.zeros(active_inputs.shape[0], latent_dim, dtype=torch.float64)
            previous_prediction: torch.Tensor | None = None
            streak: torch.Tensor | None = None
            for step in range(1, horizon + 1):
                previous_state = state_now
                state_now = torch_functional.relu(state_now @ damped_operator.T + injection)
                if policy == "reference_300":
                    if step == horizon:
                        _ = state_now @ output_weight.T + output_bias
                    continue

                increment = (state_now - previous_state).norm(dim=-1)
                if policy == "picard_test":
                    logits = state_now @ output_weight.T + output_bias
                    prediction = logits.argmax(dim=-1)
                    pairwise_margin = logits.unsqueeze(2) - logits.unsqueeze(1)
                    normalised = pairwise_margin[torch.arange(state_now.shape[0]), prediction, :] / pair_lipschitz[prediction, :]
                    normalised[torch.arange(state_now.shape[0]), prediction] = float("inf")
                    hit = normalised.min(dim=-1).values > radius_factor * increment
                elif policy == "relative":
                    if threshold is None:
                        raise ValueError("relative timing policy requires threshold")
                    hit = (increment / (1e-6 + state_now.norm(dim=-1))) < threshold
                    if hit.any():
                        _ = state_now[hit] @ output_weight.T + output_bias
                elif policy == "absolute":
                    if threshold is None:
                        raise ValueError("absolute timing policy requires threshold")
                    hit = increment < threshold
                    if hit.any():
                        _ = state_now[hit] @ output_weight.T + output_bias
                elif policy.startswith("stable_"):
                    run_length = int(policy.split("_", 1)[1])
                    logits = state_now @ output_weight.T + output_bias
                    prediction = logits.argmax(dim=-1)
                    if previous_prediction is None:
                        streak = torch.ones_like(prediction)
                    else:
                        assert streak is not None
                        streak = torch.where(prediction == previous_prediction, streak + 1, 1)
                    previous_prediction = prediction
                    hit = streak >= run_length
                else:
                    raise ValueError(f"unknown timing policy {policy}")

                if step == 1:
                    hit[:] = False
                stop_cap = horizon if policy == "absolute" else budget
                if step >= stop_cap:
                    hit[:] = True
                keep = ~hit
                if not keep.any():
                    break
                state_now = state_now[keep]
                injection = injection[keep]
                if previous_prediction is not None:
                    previous_prediction = previous_prediction[keep]
                if streak is not None:
                    streak = streak[keep]
    return time.perf_counter() - start


def benchmark_policies(
    policies: dict[str, tuple[str, float | None]],
    inputs: torch.Tensor,
    args: argparse.Namespace,
    model: dict,
) -> tuple[dict, dict]:
    names = list(policies)
    durations: dict[str, list[float]] = {name: [] for name in names}
    total_rounds = args.timing_warmups + args.timing_repeats
    for repeat in range(total_rounds):
        # Rotate which policy runs first so thermal or frequency drift does not
        # always favor one method. Each round still evaluates every policy once.
        offset = repeat % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            policy, threshold = policies[name]
            duration = timed_dynamic_run(
                policy, inputs, threshold=threshold, batch_size=args.batch_size,
                budget=args.budget, horizon=args.horizon, **model
            )
            if repeat >= args.timing_warmups:
                durations[name].append(duration)

    output = {}
    for name in names:
        values = durations[name]
        output[name] = {
            "median": statistics.median(values),
            "p25": float(np.quantile(values, 0.25)),
            "p75": float(np.quantile(values, 0.75)),
            "raw": values,
        }
    reference = np.asarray(durations["reference_300"])
    for name in names:
        paired = reference / np.asarray(durations[name])
        output[name]["speedup_vs_reference_300"] = float(np.median(paired))
        output[name]["paired_speedup_raw"] = paired.tolist()

    comparisons = {}
    comparison_pairs = {
        "picard_test_vs_damped_relative": (
            "damped_picard_released_relative_1e-5",
            "operator_enclosed_picard_test",
        ),
        "pr_verifier_vs_pr_relative": (
            "pr_released_relative_1e-5",
            "pr_candidate_operator_enclosed_test",
        ),
    }
    for label, (baseline, tested) in comparison_pairs.items():
        paired = np.asarray(durations[baseline]) / np.asarray(durations[tested])
        comparisons[label] = {
            "definition": f"{baseline} wall time / {tested} wall time",
            "median": float(np.median(paired)),
            "raw": paired.tolist(),
        }
    return output, comparisons


def select_alpha_index(alphas: np.ndarray, upper_bounds: np.ndarray) -> int:
    """Select the smallest alpha among minimisers of the outward enclosure."""
    if alphas.ndim != 1 or upper_bounds.shape != alphas.shape or alphas.size == 0:
        raise ValueError("alphas and upper_bounds must be nonempty vectors of equal shape")
    return min(
        range(alphas.size),
        key=lambda index: (float(upper_bounds[index]), float(alphas[index])),
    )


def summarise_durations(values: list[float]) -> dict[str, float | list[float]]:
    if not values:
        raise ValueError("cannot summarise an empty timing sample")
    return {
        "median": statistics.median(values),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "raw": values,
    }


def required_setup_once(checkpoint: Path, m: float) -> tuple[dict, dict[str, float]]:
    """Run the required checkpoint setup once and time each stage and the total."""
    total_start = time.perf_counter()

    load_start = time.perf_counter()
    checkpoint_digest = sha256(checkpoint)
    if checkpoint_digest != CHECKPOINT_SHA256:
        raise RuntimeError(
            f"checkpoint SHA-256 mismatch: expected {CHECKPOINT_SHA256}, found {checkpoint_digest}"
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    load_seconds = time.perf_counter() - load_start

    assembly_start = time.perf_counter()
    input_weight = state["mon.linear_module.U.weight"].double()
    input_bias = state["mon.linear_module.U.bias"].double()
    matrix_a = state["mon.linear_module.A.weight"].double()
    matrix_b = state["mon.linear_module.B.weight"].double()
    output_weight = state["Wout.weight"].double()
    output_bias = state["Wout.bias"].double()
    latent_dim = matrix_a.shape[0]
    identity = torch.eye(latent_dim, dtype=torch.float64)
    operator = (1 - m) * identity - matrix_a.T @ matrix_a + matrix_b - matrix_b.T
    assembly_seconds = time.perf_counter() - assembly_start

    enclosure_start = time.perf_counter()
    enclosures = [
        sigma_max_enclosure((1 - alpha) * identity + alpha * operator)
        for alpha in ALPHA_GRID
    ]
    upper_bounds = np.asarray(
        [entry.selected_upper for entry in enclosures], dtype=np.float64
    )
    best = select_alpha_index(ALPHA_GRID, upper_bounds)
    alpha = float(ALPHA_GRID[best])
    q_upper = float(upper_bounds[best])
    damped_operator = (1 - alpha) * identity + alpha * operator
    enclosure_seconds = time.perf_counter() - enclosure_start
    if not q_upper < 1:
        raise RuntimeError(f"operator is not certifiable: q_upper={q_upper}")

    decoder_start = time.perf_counter()
    pair_lipschitz = (
        output_weight.unsqueeze(0) - output_weight.unsqueeze(1)
    ).norm(dim=-1)
    pair_lipschitz.fill_diagonal_(float("inf"))
    decoder_seconds = time.perf_counter() - decoder_start
    required_total_seconds = time.perf_counter() - total_start

    pr_inverse_start = time.perf_counter()
    pr_inverse = torch.linalg.inv(
        (1 + PR_ALPHA) * identity - PR_ALPHA * operator
    )
    pr_inverse_seconds = time.perf_counter() - pr_inverse_start

    prepared = {
        "checkpoint_digest": checkpoint_digest,
        "input_weight": input_weight,
        "input_bias": input_bias,
        "output_weight": output_weight,
        "output_bias": output_bias,
        "operator": operator,
        "identity": identity,
        "enclosures": enclosures,
        "upper_bounds": upper_bounds,
        "best": best,
        "alpha": alpha,
        "q_upper": q_upper,
        "damped_operator": damped_operator,
        "pr_inverse": pr_inverse,
        "pair_lipschitz": pair_lipschitz,
    }
    durations = {
        "checkpoint_digest_and_warm_cache_load": load_seconds,
        "fp64_conversion_and_operator_assembly": assembly_seconds,
        "alpha_grid_outward_enclosure": enclosure_seconds,
        "decoder_pairwise_lipschitz": decoder_seconds,
        "pr_inverse_factorisation": pr_inverse_seconds,
        # Measure the complete flow directly rather than adding stage medians.
        "required_total": required_total_seconds,
    }
    return prepared, durations


def benchmark_required_setup(checkpoint: Path, args: argparse.Namespace) -> tuple[dict, dict]:
    names = (
        "checkpoint_digest_and_warm_cache_load",
        "fp64_conversion_and_operator_assembly",
        "alpha_grid_outward_enclosure",
        "decoder_pairwise_lipschitz",
        "pr_inverse_factorisation",
        "required_total",
    )
    retained: dict[str, list[float]] = {name: [] for name in names}
    prepared: dict | None = None
    rounds = args.timing_warmups + args.timing_repeats
    for repeat in range(rounds):
        prepared, durations = required_setup_once(checkpoint, args.m)
        if repeat >= args.timing_warmups:
            for name in names:
                retained[name].append(durations[name])
    if prepared is None:
        raise RuntimeError("setup benchmark executed no rounds")
    return prepared, {
        name: summarise_durations(retained[name]) for name in names
    }


def write_alpha_grid(
    path: Path,
    enclosures: list[SpectralUpperEnclosure],
    selected_index: int,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "index",
                "alpha",
                "q_schur_upper",
                "q_svd_residual_upper",
                "q_selected_upper",
                "selected_route",
                "selected",
            ]
        )
        for index, (alpha, enclosure) in enumerate(
            zip(ALPHA_GRID, enclosures)
        ):
            writer.writerow(
                [
                    index,
                    format(float(alpha), ".17g"),
                    format(enclosure.schur_upper, ".17g"),
                    "" if enclosure.svd_residual_upper is None else format(
                        enclosure.svd_residual_upper, ".17g"
                    ),
                    format(enclosure.selected_upper, ".17g"),
                    enclosure.selected_route,
                    index == selected_index,
                ]
            )
    return sha256(path)


def configure_numeric_environment() -> dict:
    """Configure and record the fp64 CPU path used for the archived evaluation."""
    flush_control_supported = bool(torch.set_flush_denormal(False))
    torch.set_grad_enabled(False)
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "torch_num_threads": torch.get_num_threads(),
        "dtype": "float64",
        "device": "cpu",
        "autocast_enabled_cpu": bool(torch.is_autocast_enabled("cpu")),
        "mixed_precision_used": False,
        "tf32_used": False,
        "tf32_applicability": "not applicable: every archived kernel runs on CPU",
        "flush_denormal_disabled": flush_control_supported,
        "rounding_backend": (
            "round-to-nearest fp64 kernels with gamma_n error inflation and "
            "numpy.nextafter outward final steps; no FPU rounding-mode switch"
        ),
        "torch_build_config": torch.__config__.show(),
        "numpy_build_config": np.__config__.CONFIG,
    }


def main() -> None:
    args = parse_args()
    environment = configure_numeric_environment()
    wall_start = time.perf_counter()
    checkpoint = args.checkpoint.expanduser().resolve()

    if args.skip_timing:
        prepared, one_setup = required_setup_once(checkpoint, args.m)
        setup_timing = {
            name: summarise_durations([duration])
            for name, duration in one_setup.items()
        }
    else:
        prepared, setup_timing = benchmark_required_setup(checkpoint, args)

    checkpoint_digest = prepared["checkpoint_digest"]
    input_weight = prepared["input_weight"]
    input_bias = prepared["input_bias"]
    output_weight = prepared["output_weight"]
    output_bias = prepared["output_bias"]
    alpha = prepared["alpha"]
    q_upper = prepared["q_upper"]
    damped_operator = prepared["damped_operator"]
    pair_lipschitz = prepared["pair_lipschitz"]
    pr_inverse = prepared["pr_inverse"]
    enclosures = prepared["enclosures"]
    upper_bounds = prepared["upper_bounds"]
    best = prepared["best"]
    alpha_grid_path = args.alpha_grid_out.expanduser().resolve()
    alpha_grid_digest = write_alpha_grid(alpha_grid_path, enclosures, best)

    diagnostic_start = time.perf_counter()
    q_raw = float(torch.linalg.svdvals(damped_operator)[0])
    q_lower = float(rayleigh_lower(damped_operator))
    selected_enclosure = enclosures[best]
    diagnostic_seconds = time.perf_counter() - diagnostic_start

    test_inputs, test_labels = load_split(args.mnist_root, False, 0, args.n, args.download_mnist)
    calibration_inputs, calibration_labels = load_split(
        args.mnist_root,
        True,
        args.calibration_start,
        args.n_calibration,
        args.download_mnist,
    )
    radius_factor = q_upper / (1 - q_upper)
    picard_model = {
        "alpha": alpha, "damped_operator": damped_operator,
        "input_weight": input_weight, "input_bias": input_bias,
        "output_weight": output_weight, "output_bias": output_bias,
        "pair_lipschitz": pair_lipschitz, "radius_factor": radius_factor,
    }

    calibration = evaluate_traces(
        calibration_inputs, calibration_labels, batch_size=args.batch_size,
        budget=args.budget, horizon=args.horizon,
        collect_slack=False, **picard_model
    )
    tuning = tune_relative_thresholds(
        calibration["relative"], calibration["changed"], calibration["cert"], args.budget
    )
    test = evaluate_traces(
        test_inputs, test_labels, batch_size=args.batch_size, budget=args.budget,
        horizon=args.horizon, collect_slack=True, **picard_model
    )
    pr = evaluate_pr_candidates(
        test_inputs,
        test_labels,
        alpha=alpha,
        operator=prepared["operator"],
        damped_operator=damped_operator,
        pr_inverse=pr_inverse,
        input_weight=input_weight,
        input_bias=input_bias,
        output_weight=output_weight,
        output_bias=output_bias,
        pair_lipschitz=pair_lipschitz,
        radius_factor=radius_factor,
        batch_size=args.batch_size,
        max_iter=PR_MAX_ITER,
    )

    test_steps: dict[str, np.ndarray] = {
        "operator_enclosed_picard_test": test["cert"],
        "damped_picard_released_relative_1e-5": first_below(
            test["relative"], CHECKPOINT_RELATIVE_THRESHOLD, args.budget
        ),
        "calibration_zero_flip_relative": first_below(test["relative"], tuning["zero_flip_threshold"], args.budget),
        "calibration_matched_mean_relative": first_below(test["relative"], tuning["matched_mean_threshold"], args.budget),
        "prediction_stable_3": stable_prediction_steps(test["prediction"], 3, args.budget),
        "prediction_stable_5": stable_prediction_steps(test["prediction"], 5, args.budget),
    }
    for threshold in ABSOLUTE_THRESHOLDS:
        test_steps[f"absolute_{threshold:g}"] = first_below(test["d"], threshold, args.horizon)

    rule_summary = {
        name: summarise_rule(steps, test["changed"], test["prediction"], test["labels"])
        for name, steps in test_steps.items()
    }
    reference_predictions = test["prediction"][:, -1]
    rule_summary["pr_candidate_operator_enclosed_test"] = (
        summarise_candidate_rule(
            pr["verifier_steps"],
            pr["verifier_predictions"],
            pr["labels"],
            reference_predictions,
        )
    )
    rule_summary["pr_released_relative_1e-5"] = summarise_candidate_rule(
        pr["relative_steps"],
        pr["relative_predictions"],
        pr["labels"],
        reference_predictions,
    )
    calibration_rules = {
        "operator_enclosed_picard_test": summarise_rule(calibration["cert"], calibration["changed"], calibration["prediction"], calibration["labels"]),
        "calibration_zero_flip_relative": summarise_rule(tuning["zero_flip_steps"], calibration["changed"], calibration["prediction"], calibration["labels"]),
        "calibration_matched_mean_relative": summarise_rule(tuning["matched_mean_steps"], calibration["changed"], calibration["prediction"], calibration["labels"]),
    }

    released = test["cert"] > 0
    released_steps = test["cert"][released]
    indices = np.flatnonzero(released)
    cert_margin = test["margin"][indices, released_steps - 1]
    cert_increment = test["d"][indices, released_steps - 1]
    base_margin = test["margin"][indices, 1]
    base_increment = test["d"][indices, 1]
    contribution = {
        "median_margin_growth_from_step_2": float(np.median(cert_margin / base_margin)),
        "median_increment_decrease_from_step_2": float(np.median(base_increment / cert_increment)),
        "median_margin_to_increment_ratio_growth_from_step_2": float(np.median((cert_margin / cert_increment) / (base_margin / base_increment))),
    }

    timing = {}
    direct_paired_speedups = {}
    if not args.skip_timing:
        timing_model = {
            **picard_model,
            "operator": prepared["operator"],
            "pr_inverse": pr_inverse,
        }
        timing, direct_paired_speedups = benchmark_policies(
            {
                "reference_300": ("reference_300", None),
                "operator_enclosed_picard_test": ("picard_test", None),
                "damped_picard_released_relative_1e-5": (
                    "relative", CHECKPOINT_RELATIVE_THRESHOLD
                ),
                "pr_candidate_operator_enclosed_test": (
                    "pr_verifier", None
                ),
                "pr_released_relative_1e-5": ("pr_relative", None),
                "calibration_zero_flip_relative": ("relative", tuning["zero_flip_threshold"]),
                "calibration_matched_mean_relative": ("relative", tuning["matched_mean_threshold"]),
                "absolute_0.0001": ("absolute", 1e-4),
            },
            test_inputs, args, timing_model,
        )

    break_even = {}
    if timing:
        online_saving = (
            timing["reference_300"]["median"]
            - timing["operator_enclosed_picard_test"]["median"]
        )
        setup_median = setup_timing["required_total"]["median"]
        workloads = setup_median / online_saving
        break_even = {
            "formula": "median required setup / (median reference_300 online time - median operator-enclosed Picard-test online time)",
            "setup_median_seconds": setup_median,
            "online_savings_per_workload_seconds": online_saving,
            "images_per_workload": args.n,
            "workloads": workloads,
            "images": workloads * args.n,
        }

    result = {
        "schema_version": SCHEMA_VERSION,
        "claim_level": "operator-enclosed evaluation with ordinary fp64 trajectory scalars",
        "not_claimed": "end-to-end certification of the ideal parameter map or executed fp64 trajectory",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_digest,
        "exact_real_operator_semantics": "final stored fp64 damped matrix interpreted coefficientwise as real; assembly rounding excluded",
        "damped_operator_sha256": sha256_array(damped_operator.numpy()),
        "pr_inverse_sha256": sha256_array(pr_inverse.numpy()),
        "recurrence_identifier": (
            "stored-fp64 dense ReLU Picard map with selected alpha and "
            "checkpoint-derived operator"
        ),
        "m": args.m,
        "alpha": alpha,
        "alpha_selection": {
            "count": int(ALPHA_GRID.size), "minimum": float(ALPHA_GRID[0]),
            "maximum": float(ALPHA_GRID[-1]),
            "criterion": "minimum outward sigma_max upper enclosure before trajectory evaluation",
            "tie_break": "smallest alpha",
            "selected_index_zero_based": int(best),
            "trajectory_data_observed": False,
            "grid_csv": str(alpha_grid_path),
            "grid_csv_sha256": alpha_grid_digest,
        },
        "q_upper": q_upper,
        "q_reported_upward_12dp": float(np.ceil(q_upper * 1e12) / 1e12),
        "q_raw_svd": q_raw,
        "q_rayleigh_lower": q_lower,
        "spectral_enclosure": {
            **selected_enclosure.to_dict(),
            "rayleigh_lower": q_lower,
            "raw_svd_observation": q_raw,
            "rounding_method": (
                "round-to-nearest fp64 error bounds followed by outward "
                "numpy.nextafter steps"
            ),
        },
        "enclosure_width": q_upper - q_lower,
        "cost_of_rigour": q_upper - q_raw,
        "n": args.n,
        "budget": args.budget,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "calibration": {
            "split": "MNIST training split",
            "start": args.calibration_start,
            "n": args.n_calibration,
            "test_disjoint": True,
            "training_independent": False,
            "checkpoint_training_note": "the released training script loads train=True without a held-out subset, so these images may have participated in checkpoint training",
            "candidate_grid": tuning["candidate_grid"],
            "zero_flip_selection": tuning["zero_flip_selection"],
            "zero_flip_threshold": tuning["zero_flip_threshold"],
            "matched_mean_selection": tuning["matched_mean_selection"],
            "matched_mean_threshold": tuning["matched_mean_threshold"],
            "rules": calibration_rules,
        },
        "test_split": "complete MNIST test set in canonical order",
        "accuracy_at_horizon": float((test["prediction"][:, -1] == test["labels"]).mean()),
        "rules": rule_summary,
        "peaceman_rachford": {
            "source": "released dense MONPeacemanRachford equations",
            "alpha": PR_ALPHA,
            "max_iter": PR_MAX_ITER,
            "relative_threshold": CHECKPOINT_RELATIVE_THRESHOLD,
            "initial_state": "state=0 and auxiliary=0",
            "hyperparameter_tuning": False,
            "candidate_verification": (
                "one damped Picard evaluation at every candidate; the "
                "claim concerns the fixed-point decision, not the PR path"
            ),
        },
        "qstar_contribution": contribution,
        "radius_over_realised_tail": quantiles(test["slack"]),
        "certified_radius": quantiles(test["radius"]),
        "realised_audit_tail": quantiles(test["tail"]),
        "trace_kernel_timing_seconds": {
            "calibration_iteration_and_decoder": calibration["iteration_seconds"],
            "calibration_picard_test_check": calibration["checker_seconds"],
            "test_iteration_and_decoder": test["iteration_seconds"],
            "test_picard_test_check": test["checker_seconds"],
            "pr_candidate_generation": pr["candidate_seconds"],
            "pr_picard_verifier": pr["verifier_seconds"],
        },
        "setup_timing_seconds": setup_timing,
        "setup_timing_protocol": {
            "warmups": 0 if args.skip_timing else args.timing_warmups,
            "repeats": 1 if args.skip_timing else args.timing_repeats,
            "os_page_cache_flushed": False,
            "checkpoint_cache_state": "warm after untimed warm-up rounds; OS page cache not flushed",
            "required_flow": "checkpoint SHA-256 and load; fp64 conversion and operator assembly; all 197 outward enclosures and alpha selection; decoder pairwise Lipschitz constants",
            "solver_specific_setup": (
                "PR inverse factorisation is timed separately and excluded "
                "from the common required_total"
            ),
            "required_total_measurement": "wall clock around the complete flow, not a sum of component medians",
            "excluded": "MNIST loading, empirical calibration, trajectories, raw SVD, Rayleigh lower bound, and independent 70-digit cross-check",
        },
        "optional_diagnostic_timing_seconds": {
            "selected_operator_raw_svd_and_rayleigh_lower": diagnostic_seconds,
            "independent_70_digit_crosscheck": "measured by the separate cross-check program, not included here",
        },
        "online_in_memory_solver_timing_seconds": timing,
        "direct_paired_speedups": direct_paired_speedups,
        "online_timing_protocol": {
            "warmups": args.timing_warmups, "repeats": args.timing_repeats,
            "active_batch_compaction": True, "inputs_preloaded": True,
            "schedule": "complete rounds with rotating policy order; paired median speedups",
            "common_recurrence_note": (
                "all damped-Picard rows use the same alpha=0.17 recurrence; "
                "the released relative row imports only its threshold. PR "
                "rows use the released PR equations and the same fixed point"
            ),
            "excluded": "checkpoint-level setup, PR inverse factorisation, and data loading",
        },
        "setup_break_even": break_even,
        "total_reproduction_wall_seconds": time.perf_counter() - wall_start,
        "environment": environment,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    trace_payload = {
        "d": test["d"], "relative_original": test["relative"], "margin": test["margin"],
        "qstar": test["margin"] / (test["margin"] + test["d"]),
        "changed": test["changed"], "prediction": test["prediction"], "labels": test["labels"],
        "q": np.asarray([q_upper]), "alpha": np.asarray([alpha]),
        "t_pr_candidate_operator_enclosed_test": pr["verifier_steps"],
        "prediction_pr_candidate_operator_enclosed_test": pr["verifier_predictions"],
        "t_pr_released_relative_1e-5": pr["relative_steps"],
        "prediction_pr_released_relative_1e-5": pr["relative_predictions"],
    }
    for name, steps in test_steps.items():
        trace_payload[f"t_{name}"] = steps
    np.savez_compressed(args.out.with_name(args.out.stem + "_traces.npz"), **trace_payload)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
