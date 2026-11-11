#!/usr/bin/env python3
"""Independent high-precision diagnostic for the stored monDEQ operator.

This is not an interval proof. It reconstructs the final fp64 damped matrix,
converts each binary64 coefficient exactly to mpmath, and checks that a
high-precision singular value lies between the archived Rayleigh lower bound
and outward upper enclosure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def exact_mpf(value: float) -> mp.mpf:
    numerator, denominator = value.as_integer_ratio()
    return mp.mpf(numerator) / denominator


def array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=70,
        help="decimal precision used by mpmath",
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=HERE / "artifacts" / "mondeq_mnist10k.json",
        help="archived monDEQ run record",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "artifacts" / "mondeq_spectral_high_precision.json",
        help="path for the diagnostic record",
    )
    args = parser.parse_args()
    wall_start = time.perf_counter()

    run = json.loads(args.run.read_text(encoding="utf-8"))
    checkpoint = Path(run["checkpoint"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    matrix_a = state["mon.linear_module.A.weight"].double()
    matrix_b = state["mon.linear_module.B.weight"].double()
    identity = torch.eye(matrix_a.shape[0], dtype=torch.float64)
    operator = (1 - run["m"]) * identity - matrix_a.T @ matrix_a + matrix_b - matrix_b.T
    alpha = run["alpha"]
    damped = ((1 - alpha) * identity + alpha * operator).numpy()
    digest = array_digest(damped)
    if digest != run["damped_operator_sha256"]:
        raise AssertionError("reconstructed damped-operator digest mismatch")

    mp.mp.dps = args.dps
    matrix = mp.matrix([[exact_mpf(float(value)) for value in row] for row in damped])
    eigenvalues = mp.eigsy(matrix.T * matrix, eigvals_only=True)
    sigma = mp.sqrt(max(eigenvalues))
    lower = mp.mpf(run["q_rayleigh_lower"])
    upper = mp.mpf(run["q_upper"])
    if not lower <= sigma <= upper:
        raise AssertionError("high-precision singular value is not bracketed")

    record = {
        "schema_version": 1,
        "role": "independent high-precision diagnostic; not an interval proof",
        "decimal_digits": args.dps,
        "damped_operator_sha256": digest,
        "sigma_max": mp.nstr(sigma, args.dps),
        "rayleigh_lower": mp.nstr(lower, 25),
        "outward_upper": mp.nstr(upper, 25),
        "upper_minus_high_precision": mp.nstr(upper - sigma, 25),
        "bracketed": True,
        "elapsed_seconds_observational": time.perf_counter() - wall_start,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
