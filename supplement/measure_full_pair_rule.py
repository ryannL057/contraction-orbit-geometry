"""Endpoint agreement: the norm-only ball against the full-pair region.

Both enclosures are exact for the same question, whether the decision now
displayed is the one the fixed point carries. Under the norm-only observation
the compatible fixed points fill the Picard ball (Theorem `prop:optimal`(ii));
once the predecessor is kept they fill the smaller Apollonius region
(Proposition `prop:full-pair-fixed`). Toward a boundary with unit normal a and
c = <a, xi> the second has support

    (q - c q^2)/(1 - q^2) * d      against      q/(1 - q) * d,

a ratio (1 - c q)/(1 + q), which is at most one for every direction and
strictly below one except at c = -1. This script measures what that costs in
forward passes on the released monDEQ, with the norm-only rule reproduced as a
self-check against the value already reported in the manuscript.

The comparison is the endpoint guarantee only. The norm-only ball also covers
every intermediate iterate; the full-pair region does not, and the manuscript
keeps the two questions apart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as torch_functional

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parent.parent

CHECKPOINT_SHA256 = "3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2"
ALPHA = 0.17
OPERATOR_M = 1.0
QBAR = 0.902921159332
REPORTED_NORM_ONLY_MEAN = 15.22


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(checkpoint: Path):
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError("checkpoint SHA-256 mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    u_weight = state["mon.linear_module.U.weight"].double()
    u_bias = state["mon.linear_module.U.bias"].double()
    a_matrix = state["mon.linear_module.A.weight"].double()
    b_matrix = state["mon.linear_module.B.weight"].double()
    w_out = state["Wout.weight"].double()
    b_out = state["Wout.bias"].double()
    identity = torch.eye(a_matrix.shape[0], dtype=torch.float64)
    operator = ((1 - OPERATOR_M) * identity - a_matrix.T @ a_matrix
                + b_matrix - b_matrix.T)
    damped = (1 - ALPHA) * identity + ALPHA * operator
    attained = float(np.linalg.svd(damped.numpy(), compute_uv=False)[0])
    if not attained <= QBAR:
        raise RuntimeError("rebuilt operator disagrees with the published bound")
    return damped, u_weight, u_bias, w_out, b_out


def load_images(root: Path, count: int) -> torch.Tensor:
    from torchvision import datasets, transforms

    dataset = datasets.MNIST(
        root.expanduser(), train=False, download=False,
        transform=transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]))
    return torch.stack(
        [dataset[index][0].reshape(-1) for index in range(count)]).double()


def measure(images: int, horizon: int, checkpoint: Path, data: Path) -> dict:
    damped, u_weight, u_bias, w_out, b_out = build(checkpoint)
    inputs = load_images(data, images)
    injection = ALPHA * (inputs @ u_weight.T + u_bias)
    decoder, offset = w_out.numpy(), b_out.numpy()
    pair_norm = np.linalg.norm(decoder[:, None, :] - decoder[None, :, :], axis=-1)
    np.fill_diagonal(pair_norm, np.inf)

    ball_radius = QBAR / (1 - QBAR)
    centre = QBAR ** 2 / (1 - QBAR ** 2)
    radius = QBAR / (1 - QBAR ** 2)

    index = np.arange(images)
    state = torch.zeros(images, damped.shape[0], dtype=torch.float64)
    previous = state.clone()
    ball_step = np.full(images, -1, dtype=np.int64)
    pair_step = np.full(images, -1, dtype=np.int64)
    ball_call = np.zeros(images, dtype=np.int64)
    pair_call = np.zeros(images, dtype=np.int64)
    binding_cosine = np.full(images, np.nan)

    with torch.no_grad():
        for step in range(1, horizon + 1):
            state = torch_functional.relu(state @ damped.T + injection)
            move = (state - previous).numpy()
            length = np.linalg.norm(move, axis=1)
            current = state.numpy()
            logits = current @ decoder.T + offset
            winner = logits.argmax(1)
            margin = (logits[index, winner][:, None] - logits) / pair_norm[winner]
            margin[index, winner] = np.inf

            fresh = (ball_step < 0) & (margin.min(1) > ball_radius * length)
            ball_step[fresh] = step
            ball_call[fresh] = winner[fresh]

            direction = np.zeros_like(move)
            moving = length > 0.0
            direction[moving] = move[moving] / length[moving, None]
            normals = decoder[winner][:, None, :] - decoder[None, :, :]
            cosine = np.einsum("kjn,kn->kj", normals, direction) / pair_norm[winner]
            requirement = (radius - cosine * centre) * length[:, None]
            slack = np.where(np.isfinite(margin), margin - requirement, np.inf)
            fresh2 = (pair_step < 0) & (slack > 0).all(axis=1)
            pair_step[fresh2] = step
            pair_call[fresh2] = winner[fresh2]
            binding_cosine[fresh2] = cosine[fresh2, slack[fresh2].argmin(1)]
            previous = state.clone()

    limit = (state.numpy() @ decoder.T + offset).argmax(1)
    both = (ball_step > 0) & (pair_step > 0)

    def summary(steps: np.ndarray, calls: np.ndarray) -> dict:
        fired = steps > 0
        return {
            "fired": int(fired.sum()),
            "mean_index": float(steps[fired].mean()),
            "median_index": float(np.median(steps[fired])),
            "p90_index": float(np.quantile(steps[fired], 0.9)),
            "disagreeing_with_limit": int((calls[fired] != limit[fired]).sum()),
        }

    used = binding_cosine[np.isfinite(binding_cosine)]
    return {
        "description": "norm-only Picard ball versus full-pair Apollonius "
                       "region, endpoint guarantee, released monDEQ",
        "checkpoint_digest": CHECKPOINT_SHA256,
        "alpha": ALPHA,
        "qbar": QBAR,
        "images": images,
        "horizon": horizon,
        "norm_only_radius_factor": ball_radius,
        "full_pair_centre_offset": centre,
        "full_pair_radius": radius,
        "norm_only": summary(ball_step, ball_call),
        "full_pair": summary(pair_step, pair_call),
        "reported_norm_only_mean": REPORTED_NORM_ONLY_MEAN,
        "paired_mean_saving_steps": float((ball_step[both] - pair_step[both]).mean()),
        "paired_pass_ratio": float(ball_step[both].mean() / pair_step[both].mean()),
        "full_pair_never_later": bool((pair_step[both] <= ball_step[both]).all()),
        "binding_cosine_mean": float(used.mean()),
        "binding_cosine_median": float(np.median(used)),
        "realised_radius_ratio_mean": float(((1 - used * QBAR) / (1 + QBAR)).mean()),
        # (1 - c*qbar)/(1 + qbar) at c = 0 and at c = 1 respectively.
        "orthogonal_radius_ratio": 1.0 / (1 + QBAR),
        "aligned_radius_ratio": (1.0 - QBAR) / (1.0 + QBAR),
        "scope": "endpoint agreement only; the norm-only ball additionally "
                 "covers every intermediate iterate",
    }



# ---------------------------------------------------------------------------
# Wall clock
# ---------------------------------------------------------------------------
#
# The saving is reported in forward passes above. That unit flatters the rule,
# because the acceptance test is itself a large fraction of one forward pass at
# ten output classes, and the full-pair test adds a per-pair inner product on
# top of it. This measures both rules as early-exit runs under the protocol the
# article uses elsewhere: warm-ups, repeats, and a rotated policy order so that
# thermal drift does not always favour the same rule.


def timed_run(policy: str, inputs: torch.Tensor, *, damped, u_weight, u_bias,
              w_out, b_out, pair_norm, batch_size: int, budget: int) -> float:
    start = time.perf_counter()
    latent = damped.shape[0]
    ball_radius = QBAR / (1 - QBAR)
    centre = QBAR ** 2 / (1 - QBAR ** 2)
    radius = QBAR / (1 - QBAR ** 2)
    with torch.no_grad():
        for begin in range(0, inputs.shape[0], batch_size):
            active = inputs[begin:min(begin + batch_size, inputs.shape[0])]
            injection = ALPHA * (active @ u_weight.T + u_bias)
            state = torch.zeros(active.shape[0], latent, dtype=torch.float64)
            for step in range(1, budget + 1):
                previous = state
                state = torch_functional.relu(state @ damped.T + injection)
                if policy == "reference":
                    if step == budget:
                        _ = state @ w_out.T + b_out
                    continue
                move = state - previous
                length = move.norm(dim=-1)
                logits = state @ w_out.T + b_out
                winner = logits.argmax(dim=-1)
                rows = torch.arange(state.shape[0])
                margin = (logits[rows, winner].unsqueeze(1) - logits) / pair_norm[winner]
                margin[rows, winner] = float("inf")
                if policy == "norm_only":
                    hit = margin.min(dim=-1).values > ball_radius * length
                elif policy == "full_pair":
                    # <dir, w_win - w_j> = (dir W^T)_win - (dir W^T)_j, so the
                    # per-pair cosines cost one matmul of the decoder's shape
                    # rather than an explicit (batch, classes, state) tensor.
                    direction = move / length.clamp_min(1e-300).unsqueeze(-1)
                    projection = direction @ w_out.T
                    cosine = (projection[rows, winner].unsqueeze(1) - projection) \
                        / pair_norm[winner]
                    requirement = (radius - cosine * centre) * length.unsqueeze(1)
                    slack = torch.where(torch.isfinite(margin), margin - requirement,
                                        torch.full_like(margin, float("inf")))
                    hit = (slack > 0).all(dim=-1)
                else:
                    raise ValueError(f"unknown policy {policy}")
                if step >= budget:
                    hit = torch.ones_like(hit)
                keep = ~hit
                if not keep.any():
                    break
                state = state[keep]
                injection = injection[keep]
    return time.perf_counter() - start


def benchmark(images: int, checkpoint: Path, data: Path, *, batch_size: int,
              budget: int, warmups: int, repeats: int) -> dict:
    damped, u_weight, u_bias, w_out, b_out = build(checkpoint)
    inputs = load_images(data, images)
    pair_norm = torch.cdist(w_out, w_out)
    pair_norm.fill_diagonal_(float("inf"))
    model = dict(damped=damped, u_weight=u_weight, u_bias=u_bias, w_out=w_out,
                 b_out=b_out, pair_norm=pair_norm, batch_size=batch_size,
                 budget=budget)

    names = ["norm_only", "full_pair"]
    durations: dict[str, list[float]] = {name: [] for name in names}
    for repeat in range(warmups + repeats):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            elapsed = timed_run(name, inputs, **model)
            if repeat >= warmups:
                durations[name].append(elapsed)

    out = {name: {"median": statistics.median(values),
                  "p25": float(np.quantile(values, 0.25)),
                  "p75": float(np.quantile(values, 0.75)),
                  "raw": values}
           for name, values in durations.items()}
    paired = np.asarray(durations["norm_only"]) / np.asarray(durations["full_pair"])
    out["paired_speedup_full_pair_over_norm_only"] = float(np.median(paired))
    out["paired_speedup_raw"] = paired.tolist()
    out["protocol"] = {"images": images, "batch_size": batch_size,
                       "budget": budget, "timing_warmups": warmups,
                       "timing_repeats": repeats,
                       "unit": "median wall-clock seconds for one complete "
                               "test-set workload, excluding reusable setup"}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=10000)
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--checkpoint", type=Path,
                        default=REPOSITORY_ROOT / "monotone_op_net/mnist_fc_model_trained.pt")
    parser.add_argument("--data", type=Path, default=REPOSITORY_ROOT / "data_mnist")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--timing-warmups", type=int, default=2)
    parser.add_argument("--timing-repeats", type=int, default=10)
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "mondeq_full_pair_endpoint.json")
    args = parser.parse_args()

    record = measure(args.images, args.horizon, args.checkpoint, args.data)
    record["online_timing_seconds"] = benchmark(
        args.images, args.checkpoint, args.data,
        batch_size=args.batch_size, budget=args.budget,
        warmups=args.timing_warmups, repeats=args.timing_repeats)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    for name in ("norm_only", "full_pair"):
        row = record[name]
        print("%-12s fired %5d  mean %7.3f  median %5.1f  p90 %5.1f  "
              "disagreeing with the limit %d"
              % (name, row["fired"], row["mean_index"], row["median_index"],
                 row["p90_index"], row["disagreeing_with_limit"]))
    print("paired saving %.3f steps (%.3f times fewer passes); never later: %s"
          % (record["paired_mean_saving_steps"], record["paired_pass_ratio"],
             record["full_pair_never_later"]))
    print("binding cosine mean %.4f, realised radius ratio %.4f "
          "(orthogonal-boundary value %.4f)"
          % (record["binding_cosine_mean"], record["realised_radius_ratio_mean"],
             record["orthogonal_radius_ratio"]))


if __name__ == "__main__":
    main()
