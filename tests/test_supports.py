"""The exact bounds must be attained, must never be exceeded, and must decide classes."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from contraction_orbits import (
    class_is_certified,
    classical_bound,
    support,
    window_support,
    worst_case_map,
)

SUPPLEMENT = Path(__file__).resolve().parent.parent / "supplement"
IN_RANGE = [(1, 0.3), (2, 0.5), (2, 0.7), (2, 0.95), (3, 0.8), (3, 0.9), (3, 0.99)]


def advance(F, z, steps):
    for _ in range(steps):
        z = F(z)
    return z


def largest_rotation(q, cosine, step):
    """Brute-force maximum over the maps z -> q R (z + xi), R a planar rotation."""
    z = q * np.exp(1j * np.linspace(0, np.pi, 200_001))
    position = sum(z**k for k in range(1, step + 1))
    return np.max(-cosine * position.real + np.sqrt(1 - cosine**2) * position.imag)


def lipschitz_constant(F, dimension):
    """Spectral norm of the linear part of an affine map."""
    origin = F(np.zeros(dimension))
    return np.linalg.norm(np.stack([F(e) - origin for e in np.eye(dimension)], axis=1), 2)


def random_unit(rng, dimension):
    x = rng.normal(size=dimension)
    return x / np.linalg.norm(x)


@pytest.mark.parametrize("step, q", IN_RANGE)
def test_closed_form_equals_a_brute_force_search(step, q):
    for cosine in np.linspace(-1, 1, 21):
        assert support(q, cosine, step) == pytest.approx(
            largest_rotation(q, cosine, step), abs=1e-9
        )


@pytest.mark.parametrize("q", [0.3, 1e-170])
def test_the_next_iterate_reaches_q_in_every_direction(q):
    assert np.all(support(q, np.linspace(-1, 1, 11), 1) == q)


@pytest.mark.parametrize("q", [0.8, 0.85, 0.9, 0.99])
def test_values_printed_in_the_paper(q):
    assert support(0.5, 1, 2) == pytest.approx(3 / 8)
    assert support(q, 1, 2) == pytest.approx(q**2 + 1 / 8)
    assert support(q, 1, 3) == pytest.approx(q**2 / 2 + (9 * q**2 - 2) ** 1.5 / 27 + 7 / 54)
    assert support(q, -1, 3) == pytest.approx(classical_bound(q, 3))


@pytest.mark.parametrize("step, q", IN_RANGE)
def test_support_falls_as_the_cosine_grows(step, q):
    # `class_is_certified` relies on this when it lowers a computed cosine.
    values = support(q, np.linspace(-1, 1, 100_001), step)
    assert np.all(np.diff(values) <= 1e-14)


def test_agrees_with_the_published_program():
    path = SUPPLEMENT / "measure_window_certification.py"
    spec = importlib.util.spec_from_file_location("published_window_program", path)
    published = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(published)
    cosines = np.random.default_rng(0).uniform(-1, 1, 5000)
    ours = window_support(0.902921159332, cosines, 3)
    np.testing.assert_allclose(
        ours, published.window_support(0.902921159332, cosines, 3), atol=1e-13
    )


@pytest.mark.parametrize("dimension", [2, 5])
@pytest.mark.parametrize("step, q", IN_RANGE)
def test_worst_case_map_is_a_contraction_that_attains_the_bound(step, q, dimension):
    rng = np.random.default_rng(1)
    u, v = rng.normal(size=(2, dimension))
    d, xi = np.linalg.norm(v - u), (v - u) / np.linalg.norm(v - u)
    for a in [random_unit(rng, dimension) for _ in range(20)] + [xi, -xi]:
        F = worst_case_map(u, v, a, q, step)
        np.testing.assert_allclose(F(u), v)
        assert lipschitz_constant(F, dimension) <= q * (1 + 1e-12)
        moved = -a @ (advance(F, v, step) - v) / d
        assert moved == pytest.approx(support(q, a @ xi, step), abs=1e-12)


@pytest.mark.parametrize("count", [1, 5, 7])  # five points in dimension five are easy to mix up
def test_worst_case_map_takes_one_point_per_row(count):
    rng = np.random.default_rng(8)
    F, points = worst_case_map(*rng.normal(size=(3, 5)), 0.9, 3), rng.normal(size=(count, 5))
    np.testing.assert_allclose(F(points), [F(point) for point in points])


def test_worst_case_map_does_not_change_with_the_arrays_that_defined_it():
    u, v = np.array([-1.0, 0.0]), np.zeros(2)
    F = worst_case_map(u, v, [1, 0], 0.9, 3)
    for _ in range(3):
        v[:] = F(v)
    assert -v[0] == pytest.approx(support(0.9, 1, 3))


@pytest.mark.parametrize("angle", [1e-13, 1e-11, 1e-9])
def test_worst_case_map_keeps_its_constant_when_a_is_nearly_parallel_to_the_step(angle):
    rng, q = np.random.default_rng(6), 0.9
    for _ in range(50):
        u, v, noise = rng.normal(size=(3, 5))
        F = worst_case_map(u, v, v - u + angle * noise, q, 3)
        assert lipschitz_constant(F, 5) <= q * (1 + 1e-12)


@pytest.mark.parametrize("step, q", IN_RANGE)
def test_maps_that_fold_the_plane_reach_the_bound_and_never_pass_it(step, q):
    # Turning and folding the plane never increases a distance. As in the module docstring,
    # points are complex numbers, u = -1 and v = 0.
    rng, count = np.random.default_rng(7), 100_000
    first, second, last = np.exp(2j * np.pi * rng.random((3, count)))
    creases = rng.normal(size=(2, count))

    def fold(z, crease):
        return crease + np.abs(z.real - crease) + 1j * z.imag

    def turn_and_fold(z):
        return last * fold(second * fold(first * z, creases[0]), creases[1])

    image_of_u = turn_and_fold(np.full(count, -1.0))
    z = advance(lambda z: q * (turn_and_fold(z) - image_of_u), np.zeros(count), step)
    for cosine in np.linspace(-1, 1, 21):
        a = cosine + 1j * np.sqrt(1 - cosine**2)
        largest, bound = np.max(-(np.conj(a) * z).real), support(q, cosine, step)
        assert 0.999 * bound <= largest <= bound + 1e-12


@pytest.mark.parametrize("dimension", [3, 8])
def test_random_nonlinear_contractions_stay_inside_the_bound(dimension):
    rng, q = np.random.default_rng(2), 0.9
    for _ in range(300):
        u, v, shift = rng.normal(size=(3, dimension))
        A, B = (m / np.linalg.norm(m, 2) for m in rng.normal(size=(2, dimension, dimension)))

        def G(z, A=A, B=B, shift=shift):
            return A @ np.maximum(B @ z + shift, 0)

        def F(z, G=G, u=u, v=v):
            return v + q * (G(z) - G(u))

        d, a = np.linalg.norm(v - u), random_unit(rng, dimension)
        cosine = np.clip(a @ (v - u) / d, -1, 1)
        for step in (1, 2, 3):
            assert -a @ (advance(F, v, step) - v) <= d * support(q, cosine, step) + 1e-12


def two_class_readout(a, offset):
    """Class 0 wins while <a, z> + offset > 0."""
    return np.stack([a, -a]) / 2, np.array([offset, -offset]) / 2


def test_certificate_is_tight():
    rng, q = np.random.default_rng(3), 0.9
    for _ in range(50):
        u, v = rng.normal(size=(2, 4))
        a, d = random_unit(rng, 4), np.linalg.norm(v - u)
        cosine = a @ (v - u) / d
        worst = max((1, 2, 3), key=lambda k: support(q, cosine, k))
        reach = d * support(q, cosine, worst)

        # Just enough margin: no contraction can change the class.
        assert class_is_certified(u, v, *two_class_readout(a, reach + 1e-6 - a @ v), q)[0]

        # Slightly less: the test refuses, and this contraction does change it.
        weight, bias = two_class_readout(a, reach - 1e-6 - a @ v)
        assert not class_is_certified(u, v, weight, bias, q)[0]
        z = advance(worst_case_map(u, v, a, q, worst), v, worst)
        assert (weight @ v + bias).argmax() == 0 and (weight @ z + bias).argmax() == 1


@pytest.mark.parametrize("dtype, smallest_step", [(np.float32, 2**-12), (np.float64, 2**-40)])
def test_rounding_never_certifies_an_unsafe_class(dtype, smallest_step):
    # The class is lost by moving straight on, where the reach q + q^2 + q^3 is rational.
    # Every input is a binary fraction, so `fractions` can decide each case exactly.
    rng = np.random.default_rng(5)
    unsafe, step = 0, 1.0
    while step >= smallest_step:
        for _ in range(40):
            q = dtype(rng.uniform(0.8, 0.99))
            reach = sum(Fraction(float(q)) ** k for k in (1, 2, 3))
            x = rng.integers(-(2**10), 2**10) / 2**10
            shared, other = rng.normal(size=(2, 6)).astype(dtype)  # equal for both classes
            u = np.array([x - step, *other], dtype=dtype)
            v = np.array([x, *other], dtype=dtype)
            weight = np.array([[-1.0, *shared], [0.0, *shared]], dtype=dtype)
            needed = Fraction(x) + Fraction(step) * reach
            offset = dtype(float(needed) * (1 + rng.normal() * np.finfo(dtype).eps))
            if x < offset and Fraction(float(offset)) <= needed:
                unsafe += 1
                bias = np.array([offset, 0.0], dtype=dtype)
                assert not class_is_certified(u, v, weight, bias, q)[0]
                assert not class_is_certified(u, v, weight, bias, q, bound="classical")[0]
        step /= 2
    assert unsafe > 100


@pytest.mark.parametrize("bound", ["exact", "classical"])
@pytest.mark.parametrize("small", [1, 1e-139, 1e-155, 1e-163, 1e-170, 1e-300])
def test_underflow_never_certifies_an_unsafe_class(small, bound):
    # The next iterate can move sideways by q times the step, which is twice the margin.
    for step, weight, q in ((small, 1, 0.9), (1, small, 0.9), (1, 1, 0.9 * small)):
        margin = q * step * weight / 2
        case = [-step, 0], [0, 0], [[0, weight], [0, 0]], [margin, 0], q
        assert not class_is_certified(*case, steps=1, bound=bound)[0]


def test_exact_bound_accepts_everything_the_classical_bound_accepts():
    rng = np.random.default_rng(4)
    u, v = rng.normal(size=(2, 2000, 6))
    v = u + 0.05 * (v - u)
    weight, bias = rng.normal(size=(10, 6)), rng.normal(size=10)
    exact = class_is_certified(u, v, weight, bias, 0.9)
    classical = class_is_certified(u, v, weight, bias, 0.9, bound="classical")
    assert np.all(exact[classical])
    assert exact.sum() > classical.sum() > 0


def test_a_fixed_point_keeps_its_class():
    z = np.array([[1.0, 2.0]])
    assert class_is_certified(z, z, np.eye(2), np.zeros(2), 0.9)[0]


@pytest.mark.parametrize(
    "u, v, weight, bias",
    [
        ((2,), (3, 2), (4, 2), (4,)),
        ((3, 2), (2,), (4, 2), (4,)),
        ((3, 2), (3, 2), (4, 3), (4,)),
        ((3, 2), (3, 2), (4, 2), (1,)),
        ((4, 2), (4, 2), (4, 2), (4, 1)),
        ((2, 3, 3), (2, 3, 3), (4, 3), (4,)),
    ],
)
def test_arrays_that_do_not_fit_together_are_refused(u, v, weight, bias):
    with pytest.raises(ValueError, match="same shape|per class"):
        class_is_certified(*map(np.ones, (u, v, weight, bias)), 0.9)


def test_a_single_score_needs_a_second_class():
    # One score is always the largest. With a class of zeros, its sign decides, and here it
    # can change: the next iterate may move back by 0.9.
    u, v = [[-1.0, 0.0]], [[0.0, 0.0]]
    with pytest.raises(ValueError, match="two classes"):
        class_is_certified(u, v, [[1.0, 0.0]], [0.5], 0.9)
    assert not class_is_certified(u, v, [[1.0, 0.0], [0.0, 0.0]], [0.5, 0.0], 0.9)


@pytest.mark.parametrize("q, step", [(0.49, 2), (0.79, 3), (1.0, 1), (0.0, 1), (0.9, 4)])
def test_values_outside_the_proved_range_are_refused(q, step):
    with pytest.raises(ValueError):
        support(q, 0.0, step)


@pytest.mark.parametrize("q, steps", [(-0.5, 1), (1.0, 3), (0.9, 0), (0.9, 2.5)])
def test_the_classical_bound_refuses_meaningless_arguments(q, steps):
    with pytest.raises((ValueError, TypeError)):
        classical_bound(q, steps)


def test_a_small_integer_type_does_not_shorten_the_horizon():
    assert classical_bound(0.5, np.int8(127)) == classical_bound(0.5, 127)


@pytest.mark.parametrize("u, a", [([0, 0], [1, 0]), ([-1, 0], [0, 0])])
def test_worst_case_map_needs_a_step_and_a_direction(u, a):
    with pytest.raises(ValueError, match="must not be zero"):
        worst_case_map(u, [0, 0], a, 0.9, 3)


@pytest.mark.parametrize(
    "u, v, a", [([-1], [0], [1]), ([-1, 0], [0], [1, 0]), ([[-1, 0]], [[0, 0]], [[1, 0]])]
)
def test_worst_case_map_needs_three_vectors_of_dimension_two_or_higher(u, v, a):
    with pytest.raises(ValueError, match="same dimension"):
        worst_case_map(u, v, a, 0.9, 3)


def test_invalid_cosines_are_refused():
    for cosine in (1.5, np.nan):
        with pytest.raises(ValueError):
            support(0.9, cosine, 2)


@pytest.mark.parametrize(
    "call",
    [
        lambda z: class_is_certified(z, np.zeros((1, 2)), np.eye(2), np.zeros(2), 0.9),
        lambda z: worst_case_map(z[0], np.zeros(2), np.ones(2), 0.9, 3),
        lambda z: worst_case_map([-1, 0], [0, 0], [1, 0], 0.9, 3)(z),
        lambda z: support(0.9, z, 3),
    ],
)
def test_complex_numbers_are_refused(call):
    with pytest.raises(TypeError, match="complex"):
        call(np.array([[1j, 0]]))
