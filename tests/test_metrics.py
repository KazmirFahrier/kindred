"""Metric correctness against hand-computed values."""

from __future__ import annotations

import math

from kindred.recommend import metrics


def test_recall_at_k() -> None:
    assert metrics.recall_at_k([1, 2, 3], {2, 4}, 3) == 0.5
    assert metrics.recall_at_k([1, 2, 3], set(), 3) == 0.0


def test_ndcg_rewards_higher_rank() -> None:
    top = metrics.ndcg_at_k([1, 9, 9], {1}, 3)
    lower = metrics.ndcg_at_k([9, 9, 1], {1}, 3)
    assert top == 1.0
    assert lower == 1.0 / math.log2(4)
    assert top > lower


def test_coverage_and_diversity() -> None:
    assert metrics.coverage([[1, 2], [2, 3]], catalog_size=4) == 0.75
    domain = {1: "film", 2: "music", 3: "film"}
    assert metrics.intra_list_diversity([1, 2, 3], domain) == 1.0
    assert metrics.intra_list_diversity([1, 3], domain) == 0.0
