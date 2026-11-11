"""Angle between the observed step and the decision normals, on the monDEQ.

Theorem `thm:threshold-curve` forces q_dagger(c) <= c, because the classical
endpoint ball already has support (q - c q^2)/(1 - q^2) in the direction -a
and that is at most q only when q <= c. The all-future directional test
therefore needs a decision normal within arccos(q) of the observed step,
whatever the contraction factor is. This script measures that angle on the
released fully connected monDEQ, so the manuscript can state which of the two
requirements actually blocks the instance.

For every test image, every iterate of the damped Picard recurrence and every
competing class, it records

    c = <a, xi>,   a = (W_win - W_j)/||W_win - W_j||,   xi = (v - u)/||v - u||,

for observed transitions at several lags. Lags above one correspond to
running F^m as the recurrence, whose certified factor is qbar^m; they are
included to show that re-timing the iteration does not change the angle.

The measurement is descriptive. It certifies nothing about the network and
does not enter any bound; it only records why the directional regime is out
of reach here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as torch_functional

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parent.parent

CHECKPOINT_SHA256 = "3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2"
ALPHA = 0.17
OPERATOR_M = 1.0
PUBLISHED_UPPER = 0.902921159332
WIDEST_CORNER = 22 / 27          # the loosest angle the theorem admits
LAGS = (1, 2, 4, 6)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_operator(checkpoint: Path):
    digest = sha256(checkpoint)
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint SHA-256 mismatch: {digest}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    input_weight = state["mon.linear_module.U.weight"].double()
    input_bias = state["mon.linear_module.U.bias"].double()
    matrix_a = state["mon.linear_module.A.weight"].double()
    matrix_b = state["mon.linear_module.B.weight"].double()
    output_weight = state["Wout.weight"].double()
    output_bias = state["Wout.bias"].double()
    identity = torch.eye(matrix_a.shape[0], dtype=torch.float64)
    operator = ((1 - OPERATOR_M) * identity - matrix_a.T @ matrix_a
                + matrix_b - matrix_b.T)
    damped = (1 - ALPHA) * identity + ALPHA * operator
    attained = float(np.linalg.svd(damped.numpy(), compute_uv=False)[0])
    if not attained <= PUBLISHED_UPPER:
        raise RuntimeError("rebuilt operator disagrees with the published bound")
    return damped, input_weight, input_bias, output_weight, output_bias, attained


def load_images(root: Path, count: int) -> torch.Tensor:
    from torchvision import datasets, transforms

    dataset = datasets.MNIST(
        root.expanduser(), train=False, download=False,
        transform=transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]))
    return torch.stack(
        [dataset[index][0].reshape(-1) for index in range(count)]).double()


def measure(images: int, iterations: int, checkpoint: Path, data: Path) -> dict:
    damped, u_weight, u_bias, w_out, b_out, attained = build_operator(checkpoint)
    inputs = load_images(data, images)
    injection = ALPHA * (inputs @ u_weight.T + u_bias)
    decoder = w_out.numpy()
    bias = b_out.numpy()
    pair_norm = np.linalg.norm(decoder[:, None, :] - decoder[None, :, :], axis=-1)
    np.fill_diagonal(pair_norm, np.inf)
    dimension = damped.shape[0]

    tally = {lag: {"samples": 0, "above_corner": 0, "max": -2.0,
                   "max_abs": 0.0, "abs_sum": 0.0} for lag in LAGS}
    window: dict[int, np.ndarray] = {}
    state = torch.zeros(images, dimension, dtype=torch.float64)
    with torch.no_grad():
        for step in range(iterations):
            state = torch_functional.relu(state @ damped.T + injection)
            window[step] = state.numpy().copy()
            for lag in LAGS:
                if step - lag not in window:
                    continue
                start, end = window[step - lag], window[step]
                move = end - start
                length = np.linalg.norm(move, axis=1)
                keep = length > 1e-13
                if not keep.any():
                    continue
                direction = move[keep] / length[keep, None]
                logits = end[keep] @ decoder.T + bias
                winner = logits.argmax(1)
                normals = decoder[winner][:, None, :] - decoder[None, :, :]
                cosines = np.einsum("kjn,kn->kj", normals, direction) / pair_norm[winner]
                # Competing classes only: the winner's own row is a zero normal.
                competing = np.ones(cosines.shape, dtype=bool)
                competing[np.arange(cosines.shape[0]), winner] = False
                cosines = cosines[competing]
                cosines = cosines[np.isfinite(cosines)]
                record = tally[lag]
                record["samples"] += int(cosines.size)
                record["above_corner"] += int((cosines >= WIDEST_CORNER).sum())
                record["max"] = max(record["max"], float(cosines.max()))
                record["max_abs"] = max(record["max_abs"], float(np.abs(cosines).max()))
                record["abs_sum"] += float(np.abs(cosines).sum())
            window.pop(step - max(LAGS), None)

    overall_max = max(record["max"] for record in tally.values())
    return {
        "description": "cosine between the observed step and competing-class "
                       "decision normals on the released monDEQ",
        "checkpoint_digest": CHECKPOINT_SHA256,
        "alpha": ALPHA,
        "operator_m": OPERATOR_M,
        "attained_spectral_norm": attained,
        "published_upper_bound": PUBLISHED_UPPER,
        "state_dimension": dimension,
        "images": images,
        "iterations": iterations,
        "lags": list(LAGS),
        "widest_corner_cosine": WIDEST_CORNER,
        "widest_corner_degrees": math.degrees(math.acos(WIDEST_CORNER)),
        "per_lag": {
            str(lag): {
                "samples": record["samples"],
                "share_above_corner": record["above_corner"] / record["samples"],
                "max_cosine": record["max"],
                "max_abs_cosine": record["max_abs"],
                "mean_abs_cosine": record["abs_sum"] / record["samples"],
            }
            for lag, record in tally.items()
        },
        "max_cosine_over_lags": overall_max,
        "most_aligned_degrees": math.degrees(math.acos(overall_max)),
        "random_direction_mean_abs_cosine": math.sqrt(2 / (math.pi * dimension)),
        "scope": "descriptive measurement; it enters no bound and certifies "
                 "nothing about the network",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=2000)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPOSITORY_ROOT / "monotone_op_net/mnist_fc_model_trained.pt")
    parser.add_argument("--data", type=Path, default=REPOSITORY_ROOT / "data_mnist")
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "mondeq_decision_angle.json")
    args = parser.parse_args()

    record = measure(args.images, args.iterations, args.checkpoint, args.data)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("state dimension %d, %d images, %d iterations"
          % (record["state_dimension"], record["images"], record["iterations"]))
    print("theorem admits c >= %.6f (%.2f degrees)"
          % (WIDEST_CORNER, record["widest_corner_degrees"]))
    for lag in LAGS:
        row = record["per_lag"][str(lag)]
        print("  lag %d: %d samples, share above corner %.6f, max %.6f, mean |c| %.6f"
              % (lag, row["samples"], row["share_above_corner"],
                 row["max_cosine"], row["mean_abs_cosine"]))
    print("most aligned observation: %.2f degrees (cosine %.6f)"
          % (record["most_aligned_degrees"], record["max_cosine_over_lags"]))
    print("random-direction mean |cosine| in this dimension: %.6f"
          % record["random_direction_mean_abs_cosine"])


if __name__ == "__main__":
    main()
