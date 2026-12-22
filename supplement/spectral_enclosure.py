"""Outward spectral enclosures used by the Mathematics case study.

This module contains only the routines imported by
``reproduce_mondeq_mnist.py``. It has no dependency on the rest of the research
repository, so the supplementary archive can run on its own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch


U64 = 2.0**-53


@dataclass(frozen=True)
class SpectralUpperEnclosure:
    """Two auditable upper bounds for one stored fp64 matrix."""

    schur_upper: float
    svd_residual_upper: float | None
    selected_upper: float
    selected_route: str

    def to_dict(self) -> dict[str, float | str | None]:
        return asdict(self)


def gamma(length: int, unit_roundoff: float = U64) -> float:
    """Standard floating-point dot-product growth factor."""
    product = length * unit_roundoff
    return product / (1.0 - product) if product < 1.0 else float("inf")


def up(value: float) -> float:
    """Move one representable fp64 value upward."""
    return float(np.nextafter(np.float64(value), np.float64(np.inf)))


def down(value: float) -> float:
    """Move one representable fp64 value downward."""
    return float(np.nextafter(np.float64(value), np.float64(-np.inf)))


def _frobenius_upper(matrix: torch.Tensor) -> float:
    """Upper-bound the exact Frobenius norm of a stored matrix."""
    count = matrix.numel()
    return up(float(matrix.norm()) / (1.0 - gamma(count + 2)))


def _gram_defect_upper(matrix: torch.Tensor) -> float:
    """Upper-bound ``||matrix^H matrix - I||_F`` for its stored entries."""
    exact_type = torch.complex128 if matrix.is_complex() else torch.float64
    work = matrix.to(exact_type)
    rows, columns = work.shape
    defect = work.conj().T @ work - torch.eye(
        columns, dtype=work.dtype, device=work.device
    )
    return up(float(defect.norm()) * (1.0 + U64) + 4.0 * gamma(rows) * columns)


def rayleigh_lower(matrix: torch.Tensor, iterations: int = 200) -> float:
    """Return a downward fp64 lower bound on ``sigma_max(matrix)``.

    The power iteration chooses a test direction only. The norm ratio in any
    direction is below the largest singular value, so it is never used as an
    upper certificate.
    """
    exact_type = torch.complex128 if matrix.is_complex() else torch.float64
    work = matrix.to(exact_type)
    gram = work.conj().T @ work
    vector = torch.ones(gram.shape[0], dtype=work.dtype, device=gram.device)
    vector = vector / vector.norm()
    for _ in range(iterations):
        image = gram @ vector
        image_norm = image.norm()
        if float(image_norm) == 0.0:
            break
        vector = image / image_norm
    computed = float((work @ vector).norm() / vector.norm())
    return down(computed * (1.0 - gamma(matrix.numel() + 2)))


def sigma_max_enclosure(matrix: torch.Tensor) -> SpectralUpperEnclosure:
    """Return both outward fp64 routes for ``sigma_max(matrix)``.

    The function intersects two independently valid routes. The first is the
    Schur bound ``sqrt(||M||_1 ||M||_infinity)`` with outward row/column sums. The
    second applies Weyl's inequality to stored SVD factors and adds outward
    bounds for their orthogonality defects, product error, and residual.
    Rayleigh quotients and truncated power iterations are not used as upper
    bounds unless they have a certified remainder:
    for ``G=diag(2,1)`` and ``v=e_2``, the quotient is one and its residual is
    zero although the largest eigenvalue is two.
    """
    exact_type = torch.complex128 if matrix.is_complex() else torch.float64
    work = matrix.to(exact_type)
    magnitude = work.abs()

    one_norm = up(
        float(magnitude.sum(dim=0).max())
        / (1.0 - gamma(work.shape[0] + 1))
    )
    infinity_norm = up(
        float(magnitude.sum(dim=1).max())
        / (1.0 - gamma(work.shape[1] + 1))
    )
    schur_upper = up(float(np.sqrt(up(one_norm * infinity_norm))))
    svd_residual_upper: float | None = None

    try:
        left, singular_values, right_h = torch.linalg.svd(
            work, full_matrices=False
        )
        rank = singular_values.numel()
        factor = up(
            float(
                np.sqrt(
                    up(
                        (1.0 + _gram_defect_upper(left))
                        * (1.0 + _gram_defect_upper(right_h.conj().T))
                    )
                )
            )
        )
        typed_values = singular_values.to(left.dtype)
        residual_matrix = work - (left * typed_values) @ right_h
        product_majorant = (
            left.abs() * singular_values.double()
        ) @ right_h.abs()
        residual = up(
            _frobenius_upper(residual_matrix)
            + up(gamma(rank + 2) * _frobenius_upper(product_majorant))
            + up(U64 * _frobenius_upper(work))
        )
        svd_residual_upper = up(
            up(float(singular_values.max()) * factor) + residual
        )
    except Exception:
        # The Schur enclosure remains valid if an SVD implementation is absent.
        pass

    if svd_residual_upper is None or schur_upper <= svd_residual_upper:
        selected_upper = schur_upper
        selected_route = "schur"
    else:
        selected_upper = svd_residual_upper
        selected_route = "svd_residual"
    return SpectralUpperEnclosure(
        schur_upper=schur_upper,
        svd_residual_upper=svd_residual_upper,
        selected_upper=selected_upper,
        selected_route=selected_route,
    )


def sigma_max_upper(matrix: torch.Tensor) -> float:
    """Backward-compatible scalar interface for the selected upper bound."""

    return sigma_max_enclosure(matrix).selected_upper
