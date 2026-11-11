#!/usr/bin/env python3
"""Audit all shipped records; optionally replay the original numerical studies."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
TESTS = (
    "test_certificate_math.py",
    "test_full_pair_math.py",
    "test_two_step_math.py",
    "test_all_future_math.py",
    "test_angular_math.py",
    "test_phase_boundary.py",
    "test_value_iteration.py",
    "test_mondeq_trace_logic.py",
    "test_symbolic_certificates.py",
    "test_endpoint_revision.py",
    "test_rotation_certificate.py",
    "test_reflection_counterexample.py",
    "test_stopping_demo.py",
    "test_decision_consequences.py",
)


def run(*arguments: str) -> None:
    print("+", " ".join(arguments), flush=True)
    subprocess.run(arguments, cwd=HERE, check=True)


def audit_only(python: str) -> None:
    run(python, "-m", "unittest", "-v", *TESTS)
    run(python, "verify_revision_details.py")
    run(python, "tail_lemmas.py")
    run(python, "certify_rotation_counterexample.py")
    run(python, "reflection_counterexample.py")
    run(
        python,
        "reproduce_value_iteration.py",
        "--verify",
        "artifacts/value_iteration_exact.json",
    )
    run(python, "audit_manuscript.py", "--english-only")
    run(python, "audit_references.py")


def full_replay(args: argparse.Namespace) -> None:
    if args.checkpoint is None or args.mnist_root is None:
        raise SystemExit("--full requires --checkpoint and --mnist-root")

    run(args.python, "reproduce_value_iteration.py")
    run(args.python, "make_synthetic_sweep.py")
    reproduction = [
        args.python,
        "reproduce_mondeq_mnist.py",
        "--checkpoint",
        str(args.checkpoint.expanduser().resolve()),
        "--mnist-root",
        str(args.mnist_root.expanduser().resolve()),
    ]
    if args.download_mnist:
        reproduction.append("--download-mnist")
    run(*reproduction)
    checkpoint = str(args.checkpoint.expanduser().resolve())
    mnist = str(args.mnist_root.expanduser().resolve())
    run(args.python, "measure_decision_angle.py", "--images", "10000",
        "--iterations", "300", "--checkpoint", checkpoint, "--data", mnist)
    run(args.python, "measure_window_certification.py",
        "--checkpoint", checkpoint, "--data", mnist)
    run(args.python, "crosscheck_spectral_high_precision.py")
    run(args.python, "make_theory_figure.py")
    run(args.python, "make_directional_figure.py")
    run(args.python, "make_mondeq_figure.py")
    audit_only(args.python)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="replay the original value-iteration and monDEQ studies and figures, then audit all records",
    )
    parser.add_argument(
        "--theory-only", action="store_true",
        help="verify fixed mathematical certificates without models, data or numerical search",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="path to the public monDEQ checkpoint; required with --full",
    )
    parser.add_argument(
        "--mnist-root",
        type=Path,
        help="directory containing the torchvision MNIST data; required with --full",
    )
    parser.add_argument(
        "--download-mnist",
        action="store_true",
        help="let torchvision download MNIST when it is missing",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for each audit or replay command",
    )
    args = parser.parse_args()

    if args.full and args.theory_only:
        parser.error("--full and --theory-only are mutually exclusive")
    if args.theory_only:
        run(args.python, "verify_theory.py")
    elif args.full:
        full_replay(args)
    else:
        audit_only(args.python)


if __name__ == "__main__":
    main()
