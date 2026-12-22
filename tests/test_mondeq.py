"""The network code must describe a contraction and must not trust its input files."""

import hashlib
import importlib.util
import io
import os
import pickle
from fractions import Fraction
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pytest

from contraction_orbits import mondeq
from contraction_orbits.mondeq import (
    ALPHA,
    MonDEQ,
    RemoteFile,
    _TensorIndex,
    proves_norm_bound,
)
from contraction_orbits.threshold import leading_minors


def test_iteration_contracts_by_the_norm_of_its_matrix():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(12, 12))
    matrix *= 0.9 / np.linalg.norm(matrix, 2)
    network = MonDEQ(
        matrix, rng.normal(size=(12, 5)), rng.normal(size=12), np.eye(12), np.zeros(12)
    )
    iterates = network.iterates(rng.normal(size=(20, 5)))
    states = [next(iterates) for _ in range(6)]
    moves = [np.linalg.norm(b - a, axis=1) for a, b in zip(states, states[1:], strict=False)]
    for before, after in zip(moves, moves[1:], strict=False):
        assert np.all(after <= 0.9 * before + 1e-12)


def test_a_proved_norm_bound_is_true():
    rng, proved = np.random.default_rng(1), 0
    for excess in (-1e-13, -1e-15, 1e-15, 1e-14, 1e-12):
        for matrix in rng.normal(size=(20, 5, 5)):
            bound = np.linalg.norm(matrix, 2) * (1 + excess)
            m = [[Fraction(x) for x in row] for row in matrix.tolist()]
            gap = [
                [
                    Fraction(bound) ** 2 * (i == j) - sum(row[i] * row[j] for row in m)
                    for j in range(5)
                ]
                for i in range(5)
            ]
            if proves_norm_bound(matrix, bound):
                proved += 1
                assert len(minors := leading_minors(gap)) == 5 and min(minors) > 0
            else:
                assert excess < 1e-12
    assert proved > 20


@pytest.mark.parametrize(
    "matrix, bound",
    [
        (np.array([[0.9]], dtype=np.float32), 0.89999997),  # the entry is 0.899999976...
        (np.full((2, 2), 2.0**-538), 1.5 * 2.0**-538),  # norm 2 * 2^-538; the squares underflow
        (np.array([[0.5]]), -0.9),
        (np.array([[0.5]]), np.nan),
    ],
)
def test_a_wrong_or_meaningless_norm_bound_is_not_proved(matrix, bound):
    assert not proves_norm_bound(matrix, bound)


def test_the_norm_proof_refuses_anything_but_a_real_matrix():
    with pytest.raises(TypeError, match="complex"):
        proves_norm_bound(np.array([[1j]]), 0.5)
    for shape in [(2,), (1, 1, 1)]:
        with pytest.raises(ValueError):
            proves_norm_bound(np.zeros(shape), 0.5)


@pytest.mark.parametrize("matrix", [[[0.3, 0.4]], [[0.3], [0.4]]])
def test_the_norm_proof_covers_matrices_that_are_not_square(matrix):
    assert proves_norm_bound(matrix, 0.5 + 1e-12) and not proves_norm_bound(matrix, 0.5 - 1e-12)


def test_the_example_counts_certified_windows_in_which_the_class_changes(monkeypatch):
    path = Path(__file__).resolve().parent.parent / "examples/mondeq_window.py"
    spec = importlib.util.spec_from_file_location("mondeq_window", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    # The state is 0, 1, 1.5, 1.75, ... and the class changes when it passes 1.2.
    network = MonDEQ(
        matrix=np.array([[0.5]]),
        input_weight=np.zeros((1, 1)),
        input_bias=np.array([1 / ALPHA]),
        weight=np.array([[0.0], [1.0]]),
        bias=np.array([1.2, 0.0]),
    )
    _, windows, changed = example.follow(network, np.zeros((1, 1)))
    assert windows > 0 and changed == 0

    # A certifier that always agrees is wrong about the window after iteration 1.
    monkeypatch.setattr(example, "class_is_certified", lambda u, v, *_: np.ones(len(v), bool))
    assert example.follow(network, np.zeros((1, 1)))[1:] == (1, 1)


def test_checkpoint_reader_refuses_other_objects():
    class Attack:
        def __reduce__(self):
            return os.system, ("true",)

    with pytest.raises(pickle.UnpicklingError, match="unexpected"):
        _TensorIndex(io.BytesIO(pickle.dumps(Attack()))).load()


def test_altered_local_file_is_refused(tmp_path):
    (tmp_path / "input.bin").write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        RemoteFile("input.bin", "https://example.invalid/input.bin", "0" * 64).fetch(tmp_path)


@pytest.mark.parametrize("error", [URLError("connection dropped"), IncompleteRead(b"half")])
def test_a_dropped_download_is_tried_twice_more(tmp_path, monkeypatch, error):
    content = b"weights"
    answers = [error, error, io.BytesIO(content), error, error, error]

    def urlopen(url, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(mondeq, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    file = RemoteFile("a.bin", "https://example.invalid", hashlib.sha256(content).hexdigest())
    assert file.fetch(tmp_path / "first").read_bytes() == content
    with pytest.raises(type(error)):
        file.fetch(tmp_path / "second")
    assert not answers
