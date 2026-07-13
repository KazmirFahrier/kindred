"""Offline recommendation metrics.

Pure functions over ranked id lists so they are trivially testable and identical
whether called from a unit test or the eval harness.
"""

from __future__ import annotations

import itertools
import math


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant items appearing in the top ``k`` recommendations."""
    if not relevant:
        return 0.0
    top = recommended[:k]
    hits = sum(1 for item in top if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def coverage(all_recommendations: list[list[int]], catalog_size: int) -> float:
    """Fraction of the catalog that appears in at least one recommendation list."""
    if catalog_size == 0:
        return 0.0
    seen: set[int] = set()
    for rec in all_recommendations:
        seen.update(rec)
    return len(seen) / catalog_size


def intra_list_diversity(recommended: list[int], domain_of: dict[int, str]) -> float:
    """Share of adjacent pairs in the list that cross domains.

    A cross-domain recommender should not return a single-domain block, so this
    rewards lists that mix film/music/book.
    """
    if len(recommended) < 2:
        return 0.0
    crossings = 0
    for a, b in itertools.pairwise(recommended):
        if domain_of.get(a) != domain_of.get(b):
            crossings += 1
    return crossings / (len(recommended) - 1)
