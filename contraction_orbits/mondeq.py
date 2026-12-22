"""The public monDEQ network from the paper, run as a plain contraction.

A monotone operator equilibrium network (Winston and Kolter, NeurIPS 2020) defines its
hidden state as the solution of z = relu(W z + U x + b). The damped iteration

    z  <-  relu(M z + alpha (U x + b)),    M = (1 - alpha) I + alpha W,

has the same solution. Since relu never increases a distance, the spectral norm of M
bounds the Lipschitz constant of this iteration. At alpha = 0.17 it is at most
LIPSCHITZ_BOUND, which lies in the range of Theorem 2; `load_network` proves this for the
matrix that it builds, in exact arithmetic.
"""

from __future__ import annotations

import gzip
import hashlib
import pickle
import time
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ALPHA = 0.17
LIPSCHITZ_BOUND = 0.902921159332


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    sha256: str

    def fetch(self, directory: Path) -> Path:
        """Return the local copy, downloading it on first use. The hash is always checked."""
        path = Path(directory) / self.name
        if path.is_file():
            self._check(path.read_bytes(), path)
            return path
        print(f"Downloading {self.url}")
        content = self._download()
        self._check(content, self.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def _download(self) -> bytes:
        for attempts_left in (2, 1, 0):
            try:
                with urlopen(self.url, timeout=60) as response:
                    return response.read()
            except (OSError, HTTPException):  # the connection failed or dropped
                if not attempts_left:
                    raise
                time.sleep(2)

    def _check(self, content: bytes, source) -> None:
        if hashlib.sha256(content).hexdigest() != self.sha256:
            raise ValueError(f"{source} does not match the SHA-256 recorded for {self.name}")


CHECKPOINT = RemoteFile(
    "mnist_fc_model_trained.pt",
    "https://raw.githubusercontent.com/locuslab/monotone_op_net/6c224c4/mnist_fc_model_trained.pt",
    "3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2",
)
TEST_IMAGES = RemoteFile(
    "t10k-images-idx3-ubyte.gz",
    "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
    "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
)


@dataclass(frozen=True)
class MonDEQ:
    matrix: np.ndarray  # M, with spectral norm at most LIPSCHITZ_BOUND
    input_weight: np.ndarray
    input_bias: np.ndarray
    weight: np.ndarray  # linear readout: class = argmax(weight @ z + bias)
    bias: np.ndarray

    def iterates(self, images: np.ndarray) -> Iterator[np.ndarray]:
        """Yield z_0 = 0, z_1, z_2, ... with one row per image."""
        injection = ALPHA * (images @ self.input_weight.T + self.input_bias)
        z = np.zeros((len(images), len(self.matrix)))
        while True:
            yield z
            z = np.maximum(z @ self.matrix.T + injection, 0.0)

    def classify(self, states: np.ndarray) -> np.ndarray:
        """Predicted class of each row."""
        return (states @ self.weight.T + self.bias).argmax(axis=1)


def proves_norm_bound(matrix: np.ndarray, bound: float) -> bool:
    """Is the spectral norm of `matrix` at most `bound`? True is a proof, in exact arithmetic.

    The norm is at most `bound` if bound^2 I - matrix^T matrix = L L^T + R, where no diagonal
    entry of the symmetric matrix R is smaller than the sum of the absolute values of the
    others in its row. L comes from a floating-point Cholesky factorization, and the exact
    remainder R is computed with integers. Rounding can therefore cost the proof, but it
    cannot make a wrong one.
    """
    matrix = np.asarray(matrix).astype(float, casting="same_kind")  # refuses complex numbers
    rows, n = matrix.shape
    bound = float(bound)
    if not 0 < bound < np.inf:
        return False
    # Taken off the diagonal, this leaves R a diagonal larger than the rounding errors in L.
    room = (max(rows, n) + 2) * n * np.finfo(float).eps * bound**2
    try:
        factor = np.linalg.cholesky((bound**2 - room) * np.eye(n) - matrix.T @ matrix)
    except np.linalg.LinAlgError:
        return False
    b, m, f = _as_integers(bound, matrix, factor)
    rest = b * b * np.eye(n, dtype=object) - m.T @ m - f @ f.T
    return bool((2 * rest.diagonal() >= abs(rest).sum(axis=1)).all())


def _as_integers(*arrays) -> list[np.ndarray]:
    """The same numbers as Python integers, all multiplied by one power of two."""
    ratios = [[x.as_integer_ratio() for x in np.ravel(array).tolist()] for array in arrays]
    scale = max(bottom for pairs in ratios for _, bottom in pairs)
    return [
        np.array([top * (scale // bottom) for top, bottom in pairs], dtype=object).reshape(
            np.shape(array)
        )
        for array, pairs in zip(arrays, ratios, strict=True)
    ]


def load_network(path: Path) -> MonDEQ:
    """Read the released checkpoint and form M in double precision."""
    state = _read_checkpoint(path)
    a, b = state["mon.linear_module.A.weight"], state["mon.linear_module.B.weight"]
    w = b - b.T - a.T @ a  # how monDEQ parameterizes W when its monotonicity m is 1
    matrix = (1 - ALPHA) * np.eye(len(w)) + ALPHA * w
    if not proves_norm_bound(matrix, LIPSCHITZ_BOUND):
        raise ValueError("the rebuilt matrix does not satisfy the published bound")
    return MonDEQ(
        matrix=matrix,
        input_weight=state["mon.linear_module.U.weight"],
        input_bias=state["mon.linear_module.U.bias"],
        weight=state["Wout.weight"],
        bias=state["Wout.bias"],
    )


def load_images(path: Path) -> np.ndarray:
    """MNIST images as rows, normalized as in the network's training code."""
    with gzip.open(path) as stream:
        pixels = np.frombuffer(stream.read(), dtype=np.uint8, offset=16).reshape(-1, 784)
    scaled = pixels.astype(np.float32) / np.float32(255)
    return ((scaled - np.float32(0.1307)) / np.float32(0.3081)).astype(np.float64)


class _TensorIndex(pickle.Unpickler):
    """The index of a PyTorch file, as (storage key, shape) pairs; nothing else may load."""

    ALLOWED = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch", "FloatStorage"): "float32",
        ("torch._utils", "_rebuild_tensor_v2"): lambda key, offset, shape, *_: (key, shape),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"unexpected {module}.{name} in the checkpoint")
        return self.ALLOWED[module, name]

    def persistent_load(self, reference):
        return reference[2]  # ("storage", type, key, device, size, view)


def _read_checkpoint(path: Path) -> dict[str, np.ndarray]:
    """Read the checkpoint without PyTorch.

    The file holds a pickled index followed by raw little-endian float32 arrays.
    """
    with open(path, "rb") as stream:
        for _ in range(3):  # magic number, format version, system information
            _TensorIndex(stream).load()
        index = _TensorIndex(stream).load()
        storage = {}
        for key in _TensorIndex(stream).load():
            size = int.from_bytes(stream.read(8), "little")
            storage[key] = np.frombuffer(stream.read(4 * size), dtype="<f4")
    return {
        name: storage[key].reshape(shape).astype(np.float64) for name, (key, shape) in index.items()
    }
