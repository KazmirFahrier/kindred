"""Matrix factorization of the user-item rating matrix (truncated SVD).

Produces latent user and item factors — the collaborative-filtering embeddings
that power both similarity search (item-item) and rating prediction (user-item).
SVD on the mean-centered matrix is deterministic given the data, so factors are
reproducible run to run.

At scale this stage becomes an ALS/implicit job on Spark; the interface
(``Factorization`` with id-indexed factor matrices) is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from kindred.warehouse_io import read_interactions

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Factorization:
    user_ids: list[int]
    item_ids: list[int]
    user_factors: FloatArray  # (n_users, dim)
    item_factors: FloatArray  # (n_items, dim)
    global_mean: float

    # Row lookups are dictionaries: ``list.index`` inside a per-item loop made one
    # request quadratic in the catalogue size.
    @cached_property
    def _user_row(self) -> dict[int, int]:
        return {u: row for row, u in enumerate(self.user_ids)}

    @cached_property
    def _item_row(self) -> dict[int, int]:
        return {i: row for row, i in enumerate(self.item_ids)}

    def predict(self, user_id: int, item_id: int) -> float:
        """Predicted rating = global mean + <user factor, item factor>."""
        u = self.user_factors[self._user_row[user_id]]
        v = self.item_factors[self._item_row[item_id]]
        return float(self.global_mean + np.dot(u, v))

    def predict_all(self, user_id: int) -> FloatArray:
        """Predicted rating for every item at once, in ``item_ids`` order."""
        u = self.user_factors[self._user_row[user_id]]
        scores: FloatArray = self.global_mean + self.item_factors @ u
        return scores

    def item_vector(self, item_id: int) -> FloatArray:
        vector: FloatArray = self.item_factors[self._item_row[item_id]]
        return vector


def _pivot(interactions: pd.DataFrame) -> tuple[list[int], list[int], FloatArray]:
    users = sorted(int(u) for u in interactions["user_id"].unique())
    items = sorted(int(i) for i in interactions["entity_id"].unique())
    u_index = {u: p for p, u in enumerate(users)}
    i_index = {i: p for p, i in enumerate(items)}
    matrix = np.zeros((len(users), len(items)), dtype=np.float64)
    mask = np.zeros_like(matrix, dtype=bool)
    for user_id, entity_id, rating in zip(
        interactions["user_id"], interactions["entity_id"], interactions["rating"], strict=True
    ):
        r = u_index[int(user_id)]
        c = i_index[int(entity_id)]
        matrix[r, c] = float(rating)
        mask[r, c] = True
    rated: FloatArray = np.where(mask, matrix, np.nan)
    return users, items, rated


def factorize(warehouse_path: Path, *, dim: int = 16) -> Factorization:
    """Truncated-SVD factorization from the warehouse."""
    return factorize_frame(read_interactions(warehouse_path), dim=dim)


def factorize_frame(interactions: pd.DataFrame, *, dim: int = 16) -> Factorization:
    """Truncated-SVD factorization of an in-memory interactions frame."""
    users, items, rated = _pivot(interactions)

    global_mean = float(np.nanmean(rated))
    # Impute unobserved cells with the global mean, then center. Simple and
    # deterministic; ALS/WR would weight observed cells but needs iteration.
    filled = np.where(np.isnan(rated), global_mean, rated) - global_mean

    u_mat, singular, vt = np.linalg.svd(filled, full_matrices=False)
    k = min(dim, singular.shape[0])
    sqrt_s = np.sqrt(singular[:k])
    user_factors = u_mat[:, :k] * sqrt_s
    item_factors = (vt[:k, :].T) * sqrt_s

    return Factorization(
        user_ids=users,
        item_ids=items,
        user_factors=user_factors.astype(np.float64),
        item_factors=item_factors.astype(np.float64),
        global_mean=global_mean,
    )
