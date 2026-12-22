#!/usr/bin/env python3
"""One observed step, and how far the next three iterates can move in each direction."""

import numpy as np

from contraction_orbits import classical_bound, window_support, worst_case_map

q = 0.9  # Lipschitz bound of the iteration
u, v = np.array([-1.0, 0.0]), np.array([0.0, 0.0])  # one observed step, of length 1

print(f"Observed step: u = (-1, 0) to v = (0, 0). Contraction constant: q = {q}.")
print("Largest move over the next three iterates, in units of the observed step:\n")
print("  direction of the move     exact   classical")
for name, degrees in [("onward", 0), ("45 degrees off", 45), ("sideways", 90), ("back", 180)]:
    move = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])
    cosine = -move @ (v - u)  # `support` measures motion against a = -move
    print(f"  {name:22s} {window_support(q, cosine, 3):8.3f} {classical_bound(q, 3):11.3f}")

print("\nThe exact values cannot be improved. A contraction that turns back this far:")
a = np.array([1.0, 0.0])
F = worst_case_map(u, v, a, q, step=3)
z = v
for k in range(1, 4):
    z = F(z)
    print(f"  iterate {k}: ({z[0]:+.3f}, {z[1]:+.3f})")
print(f"  its third iterate is {-z[0]:.3f} behind v, and F(u) = v: {np.allclose(F(u), v)}")
