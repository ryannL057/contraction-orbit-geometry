"""How far can the next iterates of a contraction move in a given direction?

Setting. F maps R^n to itself (n >= 2) with Lipschitz constant at most q < 1, and one
step v = F(u) has been observed. Write d = |v - u| and xi = (v - u) / d. For a unit
vector a, let c = <a, xi>. Over all such maps F,

    max -<a, F^k(v) - v>  =  d * support(q, c, k).

So `support` measures motion against a: c = 1 asks how far the k-th next iterate can
turn back, and c = -1 how far it can carry on.

Rotations shrunk by q go furthest. Take complex coordinates in the plane of xi and a, with
u = -1, v = 0 and a = c + i sqrt(1 - c^2). For |z| = q, the map w -> z (w + 1) turns the
plane, shrinks it by q and sends u to v. Its k-th iterate from v is z + z^2 + ... + z^k, so

    support(q, c, k)  =  max over |z| = q of  -Re( conj(a) (z + z^2 + ... + z^k) ).

Theorem 2 of the paper says that no other contraction moves further. It holds for k = 1,
for k = 2 when q >= 1/2, and for k = 3 when q >= 4/5.
"""

from __future__ import annotations

from collections.abc import Callable
from operator import index

import numpy as np

# Smallest q for which the k-step formula is proved to be the exact maximum.
SMALLEST_Q = {1: 0.0, 2: 0.5, 3: 0.8}


def support(q: float, cosine, step: int):
    """Largest motion of the `step`-th next iterate against a, in units of d."""
    q, a = _check(q, step), _direction(cosine)
    if step == 1:
        return np.full(a.shape, q)[()]
    z = _best_rotation(q, a, step)
    return -(a.conj() * sum(z**k for k in range(1, step + 1))).real


def window_support(q: float, cosine, steps: int):
    """Largest motion against a over all of the next `steps` iterates, in units of d."""
    return np.max([support(q, cosine, k) for k in range(1, _horizon(steps) + 1)], axis=0)


def classical_bound(q: float, steps: int) -> float:
    """The direction-free radius q + q^2 + ... + q^steps, in units of d."""
    q = _constant(q)
    return sum(q**k for k in range(1, _horizon(steps) + 1))


def worst_case_map(u, v, a, q: float, step: int) -> Callable[[np.ndarray], np.ndarray]:
    """A contraction with F(u) = v whose `step`-th next iterate attains the support, up to
    rounding.

    F turns the plane spanned by the observed step and a, shrinks it by the factor q,
    and sends every direction orthogonal to that plane to zero. The returned function takes
    one point, or one point per row.
    """
    q = _check(q, step)
    u, v, a = map(_real, (u, v, a))  # copies, which F keeps
    if u.ndim != 1 or len(u) < 2 or not u.shape == v.shape == a.shape:
        raise ValueError("u, v and a must be vectors of the same dimension, two or higher")
    if not (v - u).any() or not a.any():
        raise ValueError("the observed step v - u and the direction a must not be zero")
    xi, a = _unit(v - u), _unit(a)
    zeta = a - (a @ xi) * xi
    if np.linalg.norm(zeta) < 1e-12:  # a is parallel to the step, so any plane will do
        zeta = np.eye(len(xi))[np.argmin(np.abs(xi))]
    for _ in range(2):  # the second pass removes the rounding error of the first
        zeta = _unit(zeta - (zeta @ xi) * xi)
    z = _best_rotation(q, _direction(a @ xi), step)

    def contraction(points):
        offset = _real(points) - u
        moved = z * (offset @ xi + 1j * (offset @ zeta))
        return v + np.multiply.outer(moved.real, xi) + np.multiply.outer(moved.imag, zeta)

    return contraction


def class_is_certified(u, v, weight, bias, q: float, steps: int = 3, bound: str = "exact"):
    """Is the predicted class fixed for the next `steps` iterates, whatever F is?

    `u` and `v` hold consecutive states, one row per input, with v = F(u). The class of
    a state z is argmax(weight @ z + bias). Returns one boolean per row: True means that
    no F with Lipschitz constant at most q and F(u) = v can change the class at any of
    the next `steps` iterates. `bound="classical"` uses the direction-free radius. If the
    sign of a single score decides, add a second class with zero weight and bias.

    Each competing class j gives the margin <w_i - w_j, z> + b_i - b_j of the current
    winner i. Its normal has length L and makes an angle with cosine c with the observed
    step, and the class is safe from j when margin > L * d * window_support(q, c, steps).

    The arguments are taken as exact double-precision numbers. Rounding in this function can
    only make it answer False. Rounding inside F, or when the class of a later iterate is
    computed, is not covered.
    """
    if bound not in ("exact", "classical"):
        raise ValueError(f"bound must be 'exact' or 'classical', not {bound!r}")
    u, v, weight, bias = map(_real, (u, v, weight, bias))
    u, v = np.atleast_2d(u), np.atleast_2d(v)
    if v.ndim != 2 or bias.ndim != 1 or weight.shape != (len(bias), v.shape[1]):
        raise ValueError("needs one row of weight and one entry of bias per class")
    if len(bias) < 2:
        raise ValueError("needs two classes; if the sign of one score decides, add one of zeros")
    if u.shape != v.shape:
        raise ValueError("u and v must have the same shape")
    distance = _length(v - u)
    direction = (v - u) / distance
    winner = (v @ weight.T + bias).argmax(axis=1)

    margin, rise, length = (np.empty((len(v), len(weight))) for _ in range(3))
    for i in np.unique(winner):
        mine, normals = winner == i, weight[i] - weight
        margin[mine] = v[mine] @ normals.T + (bias[i] - bias)
        rise[mine] = direction[mine] @ normals.T
        length[mine] = _length(normals).T

    # A computed dot product of n numbers is off by at most about n * eps / 2 times the product
    # of the two norms (Higham, Accuracy and Stability of Numerical Algorithms, Section 3.1).
    # `rounding` is eight times as large, which also covers the differences, norms and
    # divisions above. Underflow adds less than 1e-300.
    rounding = 4 * (v.shape[1] + 2) * np.finfo(float).eps
    size = length * _length(v) + np.abs(bias[winner])[:, None] + np.abs(bias)
    margin -= rounding * size + 1e-300
    if bound == "exact":
        # The support falls as the cosine grows, so a lower cosine is the safe side.
        radius = window_support(q, np.clip(rise / length - rounding, -1.0, 1.0), steps)
    else:
        radius = classical_bound(q, steps)

    # The last factor covers the evaluation of the radius, the norms and this product.
    safe = margin > length * distance * radius * (1 + 1e-9 + rounding)
    safe[np.arange(len(v)), winner] = True
    return safe.all(axis=1)


def _real(x) -> np.ndarray:
    """A copy of x in double precision. Complex numbers are refused, not cut to real parts."""
    return np.asarray(x).astype(float, casting="same_kind")


def _constant(q: float) -> float:
    q = float(q)  # a float32 constant would carry its rounding into every power
    if not 0 < q < 1:
        raise ValueError("q must lie strictly between 0 and 1")
    return q


def _horizon(steps: int) -> int:
    steps = index(steps)
    if steps < 1:
        raise ValueError("steps must be at least 1")
    return steps


def _check(q: float, step: int) -> float:
    if step not in SMALLEST_Q:
        raise ValueError("exact values are known for steps 1, 2 and 3 only")
    q = _constant(q)
    if q < SMALLEST_Q[step]:
        raise ValueError(
            f"step {step} needs q >= {SMALLEST_Q[step]}; a map with a smaller constant "
            f"also satisfies q = {SMALLEST_Q[step]}, so passing that value stays valid"
        )
    return q


def _unit(x: np.ndarray) -> np.ndarray:
    """x scaled to length one. The first division keeps the squares from underflowing."""
    x = x / np.max(np.abs(x))
    return x / np.linalg.norm(x)


def _length(rows: np.ndarray) -> np.ndarray:
    """Euclidean norm of each row, as a column. Norms below 1e-140, whose squares can
    underflow, are rounded up to that value. This is the safe side for a certificate:
    L * d * c = <w_i - w_j, v - u> is fixed, and then L * d * support(q, c, k) grows
    with L * d."""
    return np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-140)


def _direction(cosine) -> np.ndarray:
    """The unit vector a in the complex coordinates of the module docstring."""
    c = _real(cosine)
    if not np.all(np.abs(c) <= 1 + 1e-9):
        raise ValueError("cosines must lie in [-1, 1]")
    c = np.clip(c, -1.0, 1.0)
    return c + 1j * np.sqrt(1 - c * c)


def _best_rotation(q: float, a: np.ndarray, step: int) -> np.ndarray:
    """The z with |z| = q whose `step`-th iterate moves furthest against a.

    Equations (A1) and (A2) of the paper give the cosine of a for which a z with real part
    t is best. That cosine falls from 1 to -1 as t rises to q, so bisection inverts it.
    """
    if step == 1:
        return -q * a
    s = q * q
    if step == 2:
        lowest = -0.25

        def cosine(t):
            return (2 * s - 4 * t**2 - t) / (q * np.sqrt(4 * s + 4 * t + 1))
    else:
        lowest = (np.sqrt(9 * s - 2) - 1) / 6

        def cosine(t):
            width = q * np.sqrt(9 * s**2 + 12 * s * t - 2 * s + 12 * t**2 + 4 * t + 1)
            return (-12 * t**3 - 4 * t**2 + (9 * s - 1) * t + 2 * s) / width

    low, high = np.full(a.shape, lowest), np.full(a.shape, q)
    for _ in range(55):
        middle = (low + high) / 2
        above = cosine(middle) > a.real
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    t = (low + high) / 2
    return t - 1j * np.sqrt(np.maximum(s - t * t, 0.0))
