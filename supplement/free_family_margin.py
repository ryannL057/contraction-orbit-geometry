"""Convex feasibility over the free multiplier family, with gradients.

Maximise a smooth softmin surrogate of  min( eigenvalues of H , entries of mu )
over the affine family mu = mu_0 + N y. The surrogate is concave and its
gradient follows from the eigenvectors of H, so L-BFGS converges in tens of
iterations instead of the thousands a derivative-free method needs.
A positive optimal value certifies feasibility; by strong duality that is
equivalent to B_k = b_k at the tested (q, theta).
"""
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent


def system(k, q, theta):
    z = q*np.exp(1j*theta)
    x = [0j]
    for j in range(1, k + 1):
        x.append(x[-1] + z**j)
    pairs = list(itertools.combinations(range(k + 1), 2))
    A = np.zeros((2*k, len(pairs)))
    for col, (i, j) in enumerate(pairs):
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
    b = np.zeros(2*k)
    b[2*(k - 1)] = pi.real
    b[2*(k - 1) + 1] = pi.imag
    return A, b, pairs


def basis(pairs, k, q):
    """E[p] is the matrix contribution of the p-th multiplier to H"""
    Q = q*q
    out = []
    for (i, j) in pairs:
        E = np.zeros((k, k))
        if i == 0:
            E[j - 1, j - 1] += 1
            if j - 1 >= 1:
                E[j - 2, j - 2] += -Q
        else:
            E[i - 1, i - 1] += 1
            E[j - 1, j - 1] += 1
            E[i - 1, j - 1] += -1
            E[j - 1, i - 1] += -1
            if i - 1 >= 1:
                E[i - 2, i - 2] += -Q
            if j - 1 >= 1:
                E[j - 2, j - 2] += -Q
            if i - 1 >= 1 and j - 1 >= 1:
                E[i - 2, j - 2] += Q
                E[j - 2, i - 2] += Q
        out.append(E)
    return out


def best_margin(k, q, theta, beta=60.0, restarts=2):
    A, b, pairs = system(k, q, theta)
    mu0, *_ = np.linalg.lstsq(A, b, rcond=None)
    _, sv, vt = np.linalg.svd(A)
    rank = int((sv > 1e-9*sv.max()).sum())
    N = vt[rank:].T
    E = basis(pairs, k, q)
    scale = max(1.0, float(np.abs(mu0).max()))
    EN = [sum(N[p, r]*E[p] for p in range(len(pairs))) for r in range(N.shape[1])]

    def negative_softmin(y):
        mu = mu0 + N @ y
        H = sum(m*Ei for m, Ei in zip(mu, E))
        w, V = np.linalg.eigh(H)
        values = np.concatenate([w, mu])/scale
        shift = values.min()
        weights = np.exp(-beta*(values - shift))
        total = weights.sum()
        soft = shift - np.log(total)/beta
        share = weights/total
        grad = np.zeros(N.shape[1])
        for r in range(N.shape[1]):
            dH = EN[r]
            deig = np.einsum('ij,jk,ki->i', V.T, dH, V)/scale
            dmu = (N[:, r])/scale
            grad[r] = float(share[:k] @ deig + share[k:] @ dmu)
        return -soft, -grad

    best = -np.inf
    for seed in range(restarts):
        y0 = (np.zeros(N.shape[1]) if seed == 0
              else np.random.default_rng(seed).normal(scale=0.2, size=N.shape[1]))
        res = minimize(negative_softmin, y0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 4000, "ftol": 1e-14, "gtol": 1e-12})
        mu = mu0 + N @ res.x
        H = sum(m*Ei for m, Ei in zip(mu, E))
        exact = min(float(np.linalg.eigvalsh(H).min()), float(mu.min()))/scale
        best = max(best, exact)
    return best, N.shape[1]


def admissible(k, q, n_c=11, n_th=40001):
    th = np.linspace(1e-4, np.pi - 1e-4, n_th)
    z = q*np.exp(1j*th)
    p = sum(z**j for j in range(1, k + 1))
    out = []
    for c in np.linspace(-0.9, 1.0, n_c):
        sine = np.sqrt(max(0.0, 1 - c*c))
        out.append(th[int(np.argmax(-c*p.real + sine*p.imag))])
    keep = np.unique(np.array(out))
    return keep[(keep > 2e-2) & (keep < np.pi - 2e-2)]


def scan(q=0.902921159332, horizons=(10, 12, 16), angles=7):
    """Worst margin over the admissible range, free family versus sparse."""
    import itertools as it

    out = {}
    for k in horizons:
        thetas = admissible(k, q, n_c=angles)
        free_worst, sparse_worst, dim = np.inf, np.inf, 0
        for theta in thetas:
            value, dim = best_margin(k, q, theta, beta=200.0, restarts=1)
            free_worst = min(free_worst, value)
            A, b, pairs = system(k, q, theta)
            kept = [c for c, (i, j) in enumerate(pairs)
                    if i == 0 or j - i == 1]
            S = np.zeros((len(pairs) - len(kept), len(pairs)))
            row = 0
            for c, (i, j) in enumerate(pairs):
                if not (i == 0 or j - i == 1):
                    S[row, c] = 1.0
                    row += 1
            mu, *_ = np.linalg.lstsq(np.vstack([A, S]),
                                     np.concatenate([b, np.zeros(S.shape[0])]),
                                     rcond=None)
            E = basis(pairs, k, q)
            H = sum(m*Ei for m, Ei in zip(mu, E))
            scale = max(1.0, float(np.abs(mu).max()))
            sparse_worst = min(sparse_worst,
                               min(float(np.linalg.eigvalsh(H).min()),
                                   float(mu.min()))/scale)
        out[str(k)] = {"free_dimension": dim, "angles": len(thetas),
                       "worst_free_margin": free_worst,
                       "worst_sparse_margin": sparse_worst}
    return {"qbar": q, "per_horizon": out,
            "note": "the optimum is tight, so the best attainable margin is "
                    "zero; values near zero mean feasible to solver tolerance"}


def theta_for(k, q, c, samples=80001):
    th = np.linspace(1e-5, np.pi - 1e-5, samples)
    z = q*np.exp(1j*th)
    p = sum(z**j for j in range(1, k + 1))
    sine = np.sqrt(max(0.0, 1 - c*c))
    return float(th[int(np.argmax(-c*p.real + sine*p.imag))])


def deep_scan(q=0.902921159332, c=0.09, horizons=(8, 16, 24, 32)):
    """Strict feasibility at the measured angle, horizon by horizon.

    The endpoint-ball tail only overtakes the early supports at the thirtieth
    horizon for this factor, so a proof would need certificates through about
    there; this records whether they exist numerically.
    """
    out = {}
    for k in horizons:
        theta = theta_for(k, q, c)
        margin, dim = best_margin(k, q, theta, beta=300.0, restarts=1)
        out[str(k)] = {"theta": theta, "free_dimension": dim,
                       "margin": margin, "strict": bool(margin > 1e-4)}
    return {"qbar": q, "cosine": c, "per_horizon": out}


def structure_probes(q=0.902921159332, k=12):
    """Two ansaetze that do not work, recorded so they are not retried."""
    theta = theta_for(k, q, 0.09)
    A, b, pairs = system(k, q, theta)
    bands = {}
    for band in (1, 2, 3, 4):
        zeroed = [col for col, (i, j) in enumerate(pairs)
                  if i >= 1 and j - i > band]
        S = np.zeros((len(zeroed), len(pairs)))
        for r, col in enumerate(zeroed):
            S[r, col] = 1.0
        M = np.vstack([A, S])
        rhs = np.concatenate([b, np.zeros(len(zeroed))])
        mu, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        E = basis(pairs, k, q)
        H = sum(m*Ei for m, Ei in zip(mu, E))
        scale = max(1.0, float(np.abs(mu).max()))
        bands[str(band)] = min(float(np.linalg.eigvalsh(H).min()),
                               float(mu.min()))/scale
    return {"horizon": k, "banded_margin": bands}


if __name__ == "__main__":
    import json

    record = scan()
    record["deep_scan"] = deep_scan()
    record["structure_probes"] = structure_probes()
    path = HERE / "artifacts" / "free_family_margin.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("q = %.9f" % record["qbar"])
    for k, row in sorted(record["per_horizon"].items(), key=lambda kv: int(kv[0])):
        print("  worst over angles: k = %-3s free %+.3e   sparse %+.3e"
              % (k, row["worst_free_margin"], row["worst_sparse_margin"]))
    print("at the measured angle c = %.2f:" % record["deep_scan"]["cosine"])
    for k, row in sorted(record["deep_scan"]["per_horizon"].items(),
                         key=lambda kv: int(kv[0])):
        print("  k = %-3s dim %-4d margin %+.3e  %s"
              % (k, row["free_dimension"], row["margin"],
                 "strict" if row["strict"] else "tight"))
    print("banded ansaetze at k = %d:" % record["structure_probes"]["horizon"])
    for band, value in sorted(record["structure_probes"]["banded_margin"].items()):
        print("  band %s margin %+.3e" % (band, value))
