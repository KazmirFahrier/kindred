"""Vector search over item factors.

Two backends behind one ``VectorIndex`` protocol:

* :class:`ExactIndex` — brute-force cosine, the ground truth.
* :class:`LSHIndex` — random-projection locality-sensitive hashing, an ANN
  stand-in for Qdrant/FAISS that trades recall for speed.

:func:`recall_at_k` measures the ANN backend against exact search, so the
accuracy/latency trade-off is demonstrated with a number rather than asserted.
Swapping in Qdrant is an ``add``/``query`` reimplementation; nothing upstream
changes.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _normalize(matrix: FloatArray) -> FloatArray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit: FloatArray = matrix / norms
    return unit


class VectorIndex(Protocol):
    def query(self, vector: FloatArray, k: int) -> list[int]:
        """Return up to ``k`` item ids nearest to ``vector`` (excluding itself)."""
        ...


class ExactIndex:
    """Brute-force cosine similarity. Ground truth for recall measurement."""

    def __init__(self, ids: list[int], vectors: FloatArray) -> None:
        self._ids = ids
        self._unit = _normalize(vectors)
        self._pos = {i: p for p, i in enumerate(ids)}

    def query(self, vector: FloatArray, k: int) -> list[int]:
        q = vector / (np.linalg.norm(vector) or 1.0)
        sims = self._unit @ q
        order = np.argsort(-sims)
        return [self._ids[p] for p in order[:k]]

    def query_by_id(self, item_id: int, k: int) -> list[int]:
        pos = self._pos[item_id]
        neighbors = self.query(self._unit[pos], k + 1)
        return [i for i in neighbors if i != item_id][:k]


class LSHIndex:
    """Random-projection LSH. Approximate; deterministic given ``seed``."""

    def __init__(
        self, ids: list[int], vectors: FloatArray, *, n_planes: int = 12, seed: int = 0
    ) -> None:
        self._ids = ids
        self._unit = _normalize(vectors)
        self._pos = {i: p for p, i in enumerate(ids)}
        rng = np.random.default_rng(seed)
        self._planes = rng.standard_normal((n_planes, vectors.shape[1]))
        codes = (self._unit @ self._planes.T) > 0
        self._buckets: dict[tuple[bool, ...], list[int]] = {}
        for p, code in enumerate(codes):
            key = tuple(bool(b) for b in code)
            self._buckets.setdefault(key, []).append(p)

    def _bucket_of(self, vector: FloatArray) -> tuple[bool, ...]:
        return tuple(bool(b) for b in (self._planes @ vector) > 0)

    def query(self, vector: FloatArray, k: int) -> list[int]:
        q = vector / (np.linalg.norm(vector) or 1.0)
        candidates = self._buckets.get(self._bucket_of(q), [])
        if not candidates:
            return []
        sub = self._unit[candidates]
        sims = sub @ q
        order = np.argsort(-sims)
        return [self._ids[candidates[p]] for p in order[:k]]

    def query_by_id(self, item_id: int, k: int) -> list[int]:
        pos = self._pos[item_id]
        neighbors = self.query(self._unit[pos], k + 1)
        return [i for i in neighbors if i != item_id][:k]


def recall_at_k(exact: ExactIndex, approx: LSHIndex, query_ids: list[int], k: int) -> float:
    """Mean fraction of exact top-k neighbours the ANN index also returns."""
    if not query_ids:
        return 0.0
    total = 0.0
    for item_id in query_ids:
        truth = set(exact.query_by_id(item_id, k))
        got = set(approx.query_by_id(item_id, k))
        total += len(truth & got) / max(len(truth), 1)
    return total / len(query_ids)
