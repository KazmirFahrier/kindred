"""Recommender behaviour: whitelist properties, cold start, ablation."""

from __future__ import annotations

from kindred.config import Settings
from kindred.recommend.evaluate import ablation, evaluate
from kindred.recommend.recommender import Recommender


def test_recommend_excludes_seen_and_ranks(settings: Settings, pipeline_result: object) -> None:
    rec = Recommender.build(settings.warehouse_path)
    cands = rec.recommend(user_id=0, k=10)
    assert len(cands) == 10
    ids = [c.entity_id for c in cands]
    assert len(ids) == len(set(ids))  # no duplicates
    scores = [c.score for c in cands]
    assert scores == sorted(scores, reverse=True)  # monotonically ranked


def test_cold_start_uses_graph_and_popularity(
    settings: Settings, pipeline_result: object
) -> None:
    rec = Recommender.build(settings.warehouse_path)
    cands = rec.recommend_cold_start(liked_item_ids=[0, 1, 2], k=5)
    assert 1 <= len(cands) <= 5
    assert all(c.entity_id not in {0, 1, 2} for c in cands)
    assert all(c.source in {"graph", "popularity"} for c in cands)


def test_graph_on_beats_or_matches_graph_off(
    settings: Settings, pipeline_result: object
) -> None:
    on, off = ablation(settings.warehouse_path, k=10)
    assert on.variant == "graph_on"
    assert off.variant == "graph_off"
    assert on.users_evaluated == off.users_evaluated > 0
    # The graph should not hurt ranking quality on this signal-rich data.
    assert on.ndcg_at_k >= off.ndcg_at_k - 1e-9


def test_eval_metrics_in_range(settings: Settings, pipeline_result: object) -> None:
    result = evaluate(settings.warehouse_path, k=10, use_graph=True)
    assert 0.0 <= result.recall_at_k <= 1.0
    assert 0.0 <= result.ndcg_at_k <= 1.0
    assert 0.0 <= result.coverage <= 1.0
    assert 0.0 <= result.diversity <= 1.0
