#!/usr/bin/env python3
"""An exact-rational example of the paper's all-future backward bound.

This uses one fixed q inside Theorem 3's proved regime. The theorem supplies
the guarantee over every compatible contraction; the displayed finite trace
only illustrates an attaining map. No numerical search or trajectory sampling
is used to establish that guarantee.
"""

from fractions import Fraction


def main() -> None:
    q = Fraction(4, 5)
    current_margin = Fraction(1)
    norm_only_radius = q / (1 - q)
    backward_radius = q
    print("Known contraction bound q = 4/5; observed u = (0, 0) -> v = (1, 0).")
    print("Question: must the affine margin m(x) = x[0] stay positive?")
    print()
    print(f"Classical norm-only lower bound: {current_margin - norm_only_radius}")
    print(f"Directional all-future lower bound (Theorem 3): {current_margin - backward_radius}")
    print("The directional lower bound is positive for every compatible global")
    print("Euclidean contraction in dimension >= 2, including its fixed point.")
    print()
    print("An attaining map is F(x) = (1, 0) - (4/5) x.")
    point = Fraction(1)
    print("First coordinates, starting at the observed v:")
    for step in range(6):
        print(f"  future step {step}: {point}")
        point = 1 - q * point
    print()
    print("The first future iterate attains 1/5. This example illustrates the")
    print("published theorem; the finite trace is not a proof for all maps.")
    print("See artifact/THEOREM_VERIFICATION.md for the proof and certificate map.")


if __name__ == "__main__":
    main()
