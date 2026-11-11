"""Where the angular parameterizations and their multipliers come from.

Appendix A states the second- and third-step parameterizations
\\eqref{eq:angular-two-param} and \\eqref{eq:angular-three-param} and the
quadratic certificates that prove them, with explicit multipliers. Both are
instances of one construction, which this module derives and checks.

Parameterization. Work in the plane of the scaled rotation, identify xi with
1, and write z = t + i sqrt(q^2 - t^2), so the orbit is x_j = p_j(z) with
p_j(z) = sum_{l<=j} z^l. Stationarity of the objective in the rotation angle
forces conj(a) z p_k'(z) to be real, that is

    Pi_k = z p_k'(z) = sum_{l=1..k} l z^l ,    a = -Pi_k/|Pi_k| ,
    c_k  = -Re Pi_k/|Pi_k| ,                   b_k = Re(conj(Pi_k) p_k)/|Pi_k| .

Multipliers. The certificate identity must have no linear part at the
rotation trace, which is a linear system in the multipliers: 2k equations,
one per state and component. Lemma `lem:multipliers` describes it: the
tangent to the rotation family annihilates every constraint gradient, so the
rank is at most 2k - 1; the system is solvable exactly because the extremal
angle is stationary; and away from the isolated angles where two consecutive
states are parallel the anchor and adjacent columns are independent, so the
rank is 2k - 1 and the sparse solution is unique. That leaves (k-1)(k-2)/2
free parameters, exactly the number of pairs with i >= 1 and j - i >= 2. At
k = 2 and k = 3 the construction returns the multipliers the appendix states.

Nothing here is a new claim. It records the derivation behind constants the
manuscript already carries, and the k = 4 row is kept only as a record.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
t, Q, s = sp.symbols('t Q s')


def reduce_root(expression):
    """replace s^2 by Q - t^2 so everything stays polynomial"""
    poly = sp.Poly(sp.expand(expression), s)
    out = 0
    for (degree,), coefficient in poly.terms():
        out += coefficient*(Q - t**2)**(degree//2)*(s if degree % 2 else 1)
    return sp.expand(out)


def orbit(k):
    """(Re p_k, Im p_k, Re Pi_k, Im Pi_k) and the per-step components"""
    real, imaginary = [], []
    current_re, current_im = sp.Integer(1), sp.Integer(0)
    for _ in range(k):
        current_re, current_im = (reduce_root(current_re*t - current_im*s),
                                  reduce_root(current_re*s + current_im*t))
        real.append(current_re)
        imaginary.append(current_im)
    partial_re = [sp.Integer(0)]
    partial_im = [sp.Integer(0)]
    for j in range(k):
        partial_re.append(reduce_root(partial_re[-1] + real[j]))
        partial_im.append(reduce_root(partial_im[-1] + imaginary[j]))
    pi_re = reduce_root(sum((l + 1)*real[l] for l in range(k)))
    pi_im = reduce_root(sum((l + 1)*imaginary[l] for l in range(k)))
    return partial_re, partial_im, pi_re, pi_im


PARAMETERIZATIONS = {
    2: {"w_squared": Q*(4*Q + 4*t + 1),
        "c_numerator": 2*Q - 4*t**2 - t,
        "b_numerator": Q*(2*Q + 3*t + 1)},
    3: {"w_squared": Q*(9*Q**2 + 12*Q*t - 2*Q + 12*t**2 + 4*t + 1),
        "c_numerator": -12*t**3 - 4*t**2 + (9*Q - 1)*t + 2*Q,
        "b_numerator": Q*(3*Q**2 + 5*Q*t - 2*Q + 8*t**2 + 3*t + 1)},
}

# Appendix A multipliers, in lexicographic pair order, over their stated
# denominators: k = 2 uses 2 W_2 and k = 3 uses 2 (Q + 2t) W_3.
APPENDIX_MULTIPLIERS = {
    2: (sp.Integer(2)*(Q + t), sp.Integer(1), sp.Integer(1)),
    3: (Q**2*(3*Q - 1) + 2*Q*t*(5*Q - 1) + 12*Q*t**2 + 8*t**3,
        Q**2 + 2*Q*t - Q + 4*t**2,
        2*(Q + t),
        2*(Q + 2*t)*(Q + t),
        sp.Integer(0),
        Q + 4*t + 1),
}
APPENDIX_SCALE = {2: sp.Integer(2), 3: 2*(Q + 2*t)}


def check_parameterization(k):
    p_re, p_im, pi_re, pi_im = orbit(k)
    reference = PARAMETERIZATIONS[k]
    return {
        "modulus": sp.simplify(reduce_root(pi_re**2 + pi_im**2)
                               - reference["w_squared"]),
        "angle": sp.simplify(sp.expand(-pi_re - reference["c_numerator"])),
        "support": sp.simplify(reduce_root(pi_re*p_re[k] + pi_im*p_im[k])
                               - reference["b_numerator"]),
    }


def multipliers(k):
    p_re, p_im, pi_re, pi_im = orbit(k)
    x = [(p_re[j], p_im[j]) for j in range(k + 1)]
    pairs = list(itertools.combinations(range(k + 1), 2))
    mu = {pair: sp.Symbol('m_%d_%d' % pair) for pair in pairs}
    gradient = {m: [sp.Integer(0), sp.Integer(0)] for m in range(1, k + 1)}

    def add(target, coefficient, vector):
        gradient[target][0] += coefficient*vector[0]
        gradient[target][1] += coefficient*vector[1]

    for (i, j) in pairs:
        weight = mu[(i, j)]
        if i == 0:
            add(j, 2*weight, x[j])
            if j - 1 >= 1:
                add(j - 1, -2*weight*Q, (x[j - 1][0] + 1, x[j - 1][1]))
        else:
            difference = (x[i][0] - x[j][0], x[i][1] - x[j][1])
            add(i, 2*weight, difference)
            add(j, -2*weight, difference)
            shifted = (x[i - 1][0] - x[j - 1][0], x[i - 1][1] - x[j - 1][1])
            if i - 1 >= 1:
                add(i - 1, -2*weight*Q, shifted)
            if j - 1 >= 1:
                add(j - 1, 2*weight*Q, shifted)
    gradient[k][0] -= pi_re
    gradient[k][1] -= pi_im

    equations = [reduce_root(gradient[m][r])
                 for m in range(1, k + 1) for r in range(2)]
    sparse = [mu[(i, j)] for (i, j) in pairs if i >= 1 and j - i >= 2]
    solution = sp.solve(equations + list(sparse),
                        [mu[pair] for pair in pairs], dict=True)
    if not solution:
        return pairs, None
    found = solution[0]
    return pairs, [sp.simplify(found.get(mu[pair], mu[pair])) for pair in pairs]


def lemma_checks(k, q=0.83, cosine=0.31, samples=200001):
    """Numeric counterpart of the three parts of Lemma `lem:multipliers`."""
    import itertools as it

    import numpy as np

    theta = np.arccos(cosine)
    z = q*np.exp(1j*theta)
    x = [0j]
    dx = [0j]
    for j in range(1, k + 1):
        x.append(x[-1] + z**j)
        dx.append(dx[-1] + 1j*j*z**j)
    xi = 1 + 0j
    pairs = list(it.combinations(range(k + 1), 2))
    matrix = np.zeros((2*k, len(pairs)))
    for col, (i, j) in enumerate(pairs):
        g = {m: 0j for m in range(1, k + 1)}
        if i == 0:
            g[j] += 2*x[j]
            if j - 1 >= 1:
                g[j - 1] += -2*q*q*(xi + x[j - 1])
        else:
            g[i] += 2*(x[i] - x[j])
            g[j] += 2*(x[j] - x[i])
            if i - 1 >= 1:
                g[i - 1] += -2*q*q*(x[i - 1] - x[j - 1])
            if j - 1 >= 1:
                g[j - 1] += -2*q*q*(x[j - 1] - x[i - 1])
        for m in range(1, k + 1):
            matrix[2*(m - 1), col] = g[m].real
            matrix[2*(m - 1) + 1, col] = g[m].imag
    tangent = np.zeros(2*k)
    for m in range(1, k + 1):
        tangent[2*(m - 1)] = dx[m].real
        tangent[2*(m - 1) + 1] = dx[m].imag
    pi = sum(l*z**l for l in range(1, k + 1))
    objective = np.zeros(2*k)
    objective[2*(k - 1)] = pi.real
    objective[2*(k - 1) + 1] = pi.imag
    kept = [c for c, (i, j) in enumerate(pairs) if i == 0 or j - i == 1]
    singular = np.linalg.svd(matrix[:, kept], compute_uv=False)
    partial = [0j]
    for m in range(1, k + 1):
        partial.append(partial[-1] + z**m)
    wedges = [abs((np.conjugate(partial[m - 1])*z**m).imag)
              for m in range(2, k + 1)]
    scale = max(1.0, float(np.linalg.norm(matrix)))
    return {
        "tangent_annihilates": float(np.linalg.norm(tangent @ matrix)/scale),
        "objective_orthogonal_to_tangent": float(abs(tangent @ objective)),
        "rank": int(np.linalg.matrix_rank(matrix, tol=1e-9)),
        "expected_rank": 2*k - 1,
        "kept_columns": len(kept),
        "kept_rank": int((singular > 1e-9*singular.max()).sum()),
        "smallest_wedge": float(min(wedges)) if wedges else None,
    }


def sparsity_depth(q=0.902921159332, horizons=(4, 6, 8, 10, 14), angles=61):
    """Smallest multiplier of the sparse solution, over the admissible range."""
    import itertools as it

    import numpy as np

    out = {}
    theta_grid = np.linspace(1e-6, np.pi - 1e-6, 60001)
    for k in horizons:
        z_grid = q*np.exp(1j*theta_grid)
        partial = sum(z_grid**j for j in range(1, k + 1))
        thetas = []
        for c in np.linspace(-1.0, 1.0, angles):
            sine = np.sqrt(max(0.0, 1 - c*c))
            thetas.append(theta_grid[int(np.argmax(-c*partial.real
                                                   + sine*partial.imag))])
        thetas = np.unique(np.array(thetas))
        thetas = thetas[(thetas > 5e-3) & (thetas < np.pi - 5e-3)]
        pairs = list(it.combinations(range(k + 1), 2))
        kept = [pr for pr in pairs if pr[0] == 0 or pr[1] - pr[0] == 1]
        worst = np.inf
        for theta in thetas:
            z = q*np.exp(1j*theta)
            x = [0j]
            for j in range(1, k + 1):
                x.append(x[-1] + z**j)
            A = np.zeros((2*k, len(kept)))
            for col, (i, j) in enumerate(kept):
                g = {m: 0j for m in range(1, k + 1)}
                if i == 0:
                    g[j] += 2*x[j]
                    if j - 1 >= 1:
                        g[j - 1] += -2*q*q*(1 + x[j - 1])
                else:
                    g[i] += 2*(x[i] - x[j])
                    g[j] += 2*(x[j] - x[i])
                    if i - 1 >= 1:
                        g[i - 1] += -2*q*q*(x[i - 1] - x[j - 1])
                    if j - 1 >= 1:
                        g[j - 1] += -2*q*q*(x[j - 1] - x[i - 1])
                for m in range(1, k + 1):
                    A[2*(m - 1), col] = g[m].real
                    A[2*(m - 1) + 1, col] = g[m].imag
            pi = sum(l*z**l for l in range(1, k + 1))
            rhs = np.zeros(2*k)
            rhs[2*(k - 1)] = pi.real
            rhs[2*(k - 1) + 1] = pi.imag
            mu, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            worst = min(worst, float(mu.min()))
        out[str(k)] = worst
    return {"qbar": q, "smallest_multiplier": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", type=int, nargs="*", default=[2, 3, 4])
    parser.add_argument("--output", type=Path,
                        default=HERE / "artifacts" / "angular_certificates.json")
    args = parser.parse_args()

    record = {
        "description": "derivation behind the angular parameterizations and "
                       "their certificate multipliers",
        "parameterization": {
            "Pi_k": "sum_{l=1..k} l z^l",
            "c_k": "-Re Pi_k / |Pi_k|",
            "b_k": "Re(conj(Pi_k) p_k) / |Pi_k|",
        },
        "checks": {},
        "scope": "records how existing constants are obtained; no new claim",
    }
    for k in args.horizons:
        entry = {}
        if k in PARAMETERIZATIONS:
            residuals = check_parameterization(k)
            entry["parameterization_residuals"] = {
                name: str(value) for name, value in residuals.items()}
            entry["parameterization_matches"] = all(
                value == 0 for value in residuals.values())
        pairs, found = multipliers(k)
        entry["pairs"] = ["%d%d" % pair for pair in pairs]
        entry["multipliers"] = [str(value) for value in found] if found else None
        if found and k in APPENDIX_MULTIPLIERS:
            scale = APPENDIX_SCALE[k]
            differences = [sp.simplify(sp.together(value*scale - reference))
                           for value, reference in zip(found,
                                                       APPENDIX_MULTIPLIERS[k])]
            entry["appendix_differences"] = [str(d) for d in differences]
            entry["reproduces_appendix"] = all(d == 0 for d in differences)
        entry["lemma"] = lemma_checks(k)
        record["checks"][str(k)] = entry

    record["sparsity_depth"] = sparsity_depth()
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print("smallest sparse multiplier by horizon at qbar:")
    for k, value in sorted(record["sparsity_depth"]["smallest_multiplier"].items(),
                           key=lambda kv: int(kv[0])):
        print("   k = %-3s %.3e" % (k, value))
    for k in args.horizons:
        entry = record["checks"][str(k)]
        print("k = %d" % k)
        if "parameterization_matches" in entry:
            print("   parameterization reproduces the appendix: %s"
                  % entry["parameterization_matches"])
        if "reproduces_appendix" in entry:
            print("   multipliers reproduce the appendix:        %s"
                  % entry["reproduces_appendix"])
        lemma = entry["lemma"]
        print("   tangent annihilates the constraints:        %.2e"
              % lemma["tangent_annihilates"])
        print("   objective orthogonal to the tangent:        %.2e"
              % lemma["objective_orthogonal_to_tangent"])
        print("   rank %d (expected %d); kept columns %d of rank %d"
              % (lemma["rank"], lemma["expected_rank"],
                 lemma["kept_columns"], lemma["kept_rank"]))
        if entry["multipliers"] and k not in APPENDIX_MULTIPLIERS:
            for name, value in zip(entry["pairs"], entry["multipliers"]):
                print("     mu_%s = %s" % (name, value))


if __name__ == "__main__":
    main()
