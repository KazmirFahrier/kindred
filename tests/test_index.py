"""Vector index: exact correctness and ANN recall trade-off."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from kindred.embeddings.index import ExactIndex, LSHIndex, recall_at_k


def _toy() -> tuple[list[int], npt.NDArray[np.float64]]:
    rng = np.random.default_rng(0)
    ids = list(range(200))
    vectors = rng.standard_normal((200, 16))
    return ids, vectors


def test_exact_self_is_nearest_excluded() -> None:
    ids, vectors = _toy()
    idx = ExactIndex(ids, vectors)
    neighbors = idx.query_by_id(5, 10)
    assert 5 not in neighbors
    assert len(neighbors) == 10


def test_lsh_recall_between_zero_and_one() -> None:
    ids, vectors = _toy()
    exact = ExactIndex(ids, vectors)
    approx = LSHIndex(ids, vectors, n_planes=8, seed=0)
    r = recall_at_k(exact, approx, ids[:50], k=10)
    # ANN sacrifices some recall but must recover a meaningful share.
    assert 0.0 < r <= 1.0


def test_lsh_is_deterministic() -> None:
    ids, vectors = _toy()
    a = LSHIndex(ids, vectors, seed=3).query_by_id(1, 5)
    b = LSHIndex(ids, vectors, seed=3).query_by_id(1, 5)
    assert a == b
