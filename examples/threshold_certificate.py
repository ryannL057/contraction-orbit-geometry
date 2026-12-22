#!/usr/bin/env python3
"""Recheck the proof of the threshold 0.853 (Theorem 3) in exact rational arithmetic."""

import sys

from contraction_orbits.threshold import threshold_bracket, verify

low, high = threshold_bracket()
print("Theorem 3, for dimension two or higher. Against the observed step, no later iterate can")
print("move further than the next one can, exactly when q is at most")
print(f"q_dagger = {float(low + high) / 2:.7f}..., a root of\n")
print("  P(q) = 108 q^6 - 99 q^4 + 108 q^3 - 106 q^2 + 28 q - 3.\n")
print("Bounds on the motion against the observed step, in units of its length:\n")

checks = verify()
for check in checks:
    print(f"  [{'ok' if check.holds else 'FAILED'}] {check.subject + ':':17s} {check.claim}")

if not all(check.holds for check in checks):
    sys.exit("\nThe certificate does not hold.")
print(f"\nAll {len(checks)} checks hold exactly, using fractions and no floating point.")
