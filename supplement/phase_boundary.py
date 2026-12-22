"""Threshold curve for the all-future directional support.

Theorem `thm:all-future-backward` fixes one direction, the one opposed to the
observed step (c = 1), and reports the single factor q_dagger = 0.85316953...
below which the first-step bound q*d governs every later iterate.

This module parameterizes the second-step rotation crossing Q_2(c),
defined by b_2(Q_2(c), c) = Q_2(c), with inverse C_2(q). It is not
the whole all-future threshold: the third step also constrains that threshold.
The symbol q_dagger is reserved for the aligned all-future constant.
Two facts make the second-step curve explicit.

1.  Setting b_2(q, c_2(t)) = q in the second-step parameterization
    `eq:angular-two-param` and clearing the radical reduces to the conic

        9 t^2 + (12 q^2 + 2) t + 4 q^4 = 0,

    whose admissible root is t_dagger(q) = (sqrt(12 q^2 + 1) - 1)/9 - 2q^2/3.

2.  12 q^2 + 1 = r^2 is a Pell conic, so the whole curve is rational:

        q(m) = 2m / (1 - 12 m^2)
        t(m) = -32 m^4 / (1 - 12 m^2)^2
        c(m) = 4m (1 - 16 m^2 - 16 m^4) / (1 - 12 m^2)^2.

    Every point with rational m is therefore exactly rational, including the
    radical sqrt(4q^2 + 4t + 1) = 2q^2 + 3t + 1 that the support formulas use.

Status of what is computed here.

*   The rational identities are exact and are re-derived in
    `test_phase_boundary.py` with standard-library fractions only.
*   The horizon scan `worst_horizon` and the slack table evaluate the
    *affine/rotation family* support b_k. That family is proved to equal the
    nonlinear support at k = 2 for q >= 1/2 and at k = 3 for q >= 4/5
    (`thm:angular-finite`). At other horizons it is a lower bound realised by
    an explicit globally compatible map, so it certifies necessity but not
    sufficiency. Nothing here replaces a proof.
"""

from fractions import Fraction as R
import json
import math
import os


# --------------------------------------------------------------------------
# Exact rational parameterization of the threshold curve
# --------------------------------------------------------------------------

def curve_point(m):
    """Return (q, t, c) on the threshold curve for rational m, exactly."""
    m = R(m)
    den = 1 - 12 * m * m
    q = 2 * m / den
    t = -32 * m ** 4 / den ** 2
    c = 4 * m * (1 - 16 * m * m - 16 * m ** 4) / den ** 2
    return q, t, c


def conic_residual(q, t):
    """9 t^2 + (12 q^2 + 2) t + 4 q^4; zero exactly on the curve."""
    return 9 * t * t + (12 * q * q + 2) * t + 4 * q ** 4


def radical(q, t):
    """sqrt(4 q^2 + 4 t + 1), rational on the curve where it equals 2q^2+3t+1."""
    return 2 * q * q + 3 * t + 1


def support_two(q, t):
    """b_2 at the angle c_2(t); equals q exactly on the curve."""
    return q * q * (2 * q * q + 3 * t + 1) / (q * radical(q, t))


def angle_two(q, t):
    """c_2(t) from eq:angular-two-param, using the rational radical."""
    return (2 * q * q - 4 * t * t - t) / (q * radical(q, t))


# --------------------------------------------------------------------------
# Numeric horizon scan over the affine/rotation family (not a proof)
# --------------------------------------------------------------------------

def supports(q, c, kmax, ntheta=200001):
    """b_k(q, c) for k = 1..kmax followed by the k = inf value.

    b_k is the support function of the planar curve
    theta -> (-Re p_k(q e^{i theta}), Im p_k(q e^{i theta})) with
    p_k(z) = sum_{l=1..k} z^l. The k = inf entry has the closed form
    (q - c q^2)/(1 - q^2): the Moebius image z -> z/(1-z) sends |z| = q to the
    classical Apollonius endpoint ball, so the infinite horizon is the
    classical fixed-point enclosure.
    """
    import numpy as np
    theta = np.linspace(0.0, math.pi, ntheta)
    z = q * np.exp(1j * theta)
    s = math.sqrt(max(0.0, 1.0 - c * c))
    out = []
    partial = np.zeros_like(z)
    power = np.ones_like(z)
    for _ in range(kmax):
        power = power * z
        partial = partial + power
        out.append(float(np.max(-c * partial.real + s * partial.imag)))
    out.append((q - c * q * q) / (1.0 - q * q))
    return out


def worst_horizon(q, c, ntheta=200001):
    """Return (value, k) maximising b_k; k is math.inf when the limit wins."""
    import numpy as np
    kmax = max(6, min(3000, int(math.ceil(math.log(1e-15) / math.log(q))) + 2))
    vals = supports(q, c, kmax, ntheta)
    finite, tail = vals[:-1], vals[-1]
    best_k = int(np.argmax(finite)) + 1
    if tail > finite[best_k - 1]:
        return tail, math.inf
    return finite[best_k - 1], best_k


# --------------------------------------------------------------------------
# Where the second and third steps exchange roles
# --------------------------------------------------------------------------
#
# Theorem thm:threshold-curve proves the second step sets the threshold for
# c <= 199/200. It does not locate the exact direction at which the third step
# takes over. That location is found here numerically, and the manuscript
# reports it as such.

def _support_mp(step, q, c, grid=48):
    """b_step(q, c) in extended precision: coarse scan, then Newton."""
    import mpmath as mp
    sine = mp.sqrt(1 - c * c)

    def negative(theta):
        z = q * mp.e ** (1j * theta)
        partial = sum(z ** l for l in range(1, step + 1))
        return -(-c * mp.re(partial) + sine * mp.im(partial))

    seed = min((mp.pi * i / grid for i in range(grid + 1)), key=negative)
    theta = mp.findroot(lambda t: mp.diff(negative, t), seed)
    return -negative(theta)


def _threshold_mp(step, c, seed="0.8523"):
    """Solve b_step(q, c) = q for q."""
    import mpmath as mp
    return mp.findroot(lambda q: _support_mp(step, q, c) - q, mp.mpf(seed))


def aligned_crossing(digits=25, iterations=32):
    """Locate 1 - c where the second- and third-step thresholds coincide.

    Returns the crossing, its angle in degrees, and the common threshold.
    """
    import mpmath as mp
    mp.mp.dps = digits

    def gap(u):
        c = 1 - u
        return _threshold_mp(2, c) - _threshold_mp(3, c)

    lo, hi = mp.mpf("1e-8"), mp.mpf("1e-4")
    gap_lo, gap_hi = gap(lo), gap(hi)
    if gap_lo * gap_hi > 0:
        raise AssertionError("the crossing is not bracketed")
    for _ in range(iterations):
        mid = mp.sqrt(lo * hi)
        gap_mid = gap(mid)
        if gap_lo * gap_mid <= 0:
            hi, gap_hi = mid, gap_mid
        else:
            lo, gap_lo = mid, gap_mid
    crossing = mp.sqrt(lo * hi)
    c = 1 - crossing
    return {"one_minus_c": float(crossing),
            "degrees": float(mp.acos(c) * 180 / mp.pi),
            "threshold_at_crossing": float(_threshold_mp(2, c)),
            "proved_inactive_below_degrees":
                float(mp.acos(mp.mpf(199) / 200) * 180 / mp.pi),
            "note": "numerically located; the theorem proves only that the "
                    "third-step constraint is inactive for c <= 199/200"}


# --------------------------------------------------------------------------
# Artifact
# --------------------------------------------------------------------------

def build(path=None):
    ms = ["1/6", "3/17", "4/23", "5/28", "1/5"]
    points = []
    for m in ms:
        q, t, c = curve_point(R(m))
        assert conic_residual(q, t) == 0
        assert radical(q, t) ** 2 == 4 * q * q + 4 * t + 1
        assert support_two(q, t) == q
        assert angle_two(q, t) == c
        points.append({"m": m, "q": str(q), "t": str(t), "c": str(c),
                       "q_float": float(q), "c_float": float(c)})

    slack = []
    for qf in (0.85, 0.84, 0.82, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50):
        c = _angle_of(qf)
        vals = supports(qf, c, 8)
        slack.append({"q": qf, "c": c,
                      "b_minus_q": {str(k + 1): vals[k] - qf for k in range(8)},
                      "b_inf_minus_q": vals[-1] - qf})

    grid = []
    for qf in (0.30, 0.50, 0.65, 0.75, 0.80, 0.83, 0.86, 0.90, 0.95):
        row = {"q": qf, "k_star": {}}
        for c in (1.0, 0.99, 0.95, 0.9, 0.8, 0.6, 0.0, -1.0):
            _, k = worst_horizon(qf, c)
            row["k_star"][str(c)] = "inf" if k is math.inf else k
        grid.append(row)

    data = {
        "description": "Threshold curve q_dagger(c) for the all-future "
                       "directional support, and the worst-horizon phase map.",
        "rational_parameterization": {
            "q": "2m/(1-12m^2)",
            "t": "-32m^4/(1-12m^2)^2",
            "c": "4m(1-16m^2-16m^4)/(1-12m^2)^2",
            "conic": "9t^2+(12q^2+2)t+4q^4=0",
        },
        "exact_curve_points": points,
        "aligned_endpoint": {
            "c": 1,
            "q_second_step": "(2+sqrt2)/4",
            "q_second_step_float": (2 + math.sqrt(2)) / 4,
            "q_third_step_float": 0.85316953,
            "note": "the third step wins only at c = 1 and on a sliver beside it",
        },
        "aligned_crossing": aligned_crossing(),
        "half_integer_edge": {"q": "1/2", "c": "22/27"},
        "affine_family_slack_along_curve": slack,
        "affine_family_phase_map": grid,
        "scope": "Rational identities exact. Horizon scan and slack are the "
                 "affine/rotation family: proved equal to the nonlinear "
                 "support at k=2 for q>=1/2 and k=3 for q>=4/5, a realised "
                 "lower bound otherwise.",
    }
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "artifacts", "phase_boundary.json")
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return data


def _angle_of(qf, lo=1e-6, hi=0.2126):
    """Numeric inverse of q(m), then c(m); float helper for the slack table."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(curve_point(R(mid).limit_denominator(10 ** 12))[0]) < qf:
            lo = mid
        else:
            hi = mid
    return float(curve_point(R(lo).limit_denominator(10 ** 12))[2])


if __name__ == "__main__":
    out = build()
    print("exact curve points")
    for p in out["exact_curve_points"]:
        print("  m=%-6s q=%-12s c=%-16s  (%.9f, %.9f)"
              % (p["m"], p["q"], p["c"], p["q_float"], p["c_float"]))
    print("\nslack below q along the curve (affine family)")
    for row in out["affine_family_slack_along_curve"]:
        print("  c=%.6f q=%.4f  b3-q=%+.2e  b4-q=%+.2e  binf-q=%+.2e"
              % (row["c"], row["q"], row["b_minus_q"]["3"],
                 row["b_minus_q"]["4"], row["b_inf_minus_q"]))
