"""Recommender behaviour: whitelist properties, cold start, ablation."""

from __future__ import annotations

import pandas as pd

from kindred.config import Settings
from kindred.data.synthetic import generate_sources
from kindred.graph.build import build_taste_graph_from_entities
from kindred.pipeline.etl import clean_entities
from kindred.recommend.evaluate import _leave_last_out, ablation, compare, evaluate, seed_sweep
from kindred.recommend.recommender import Recommender
from kindred.warehouse_io import read_interactions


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


def test_held_out_items_are_never_in_the_users_history(
    settings: Settings, pipeline_result: object
) -> None:
    # The recommender skips items the user has rated, so a held-out item that is
    # also in their history could never be a hit.
    train, test = _leave_last_out(read_interactions(settings.warehouse_path))
    seen = train.groupby("user_id")["entity_id"].agg(set)
    assert test
    assert all(item not in seen[user] for user, item in test.items())


def test_split_does_not_depend_on_row_order() -> None:
    s = generate_sources(seed=1729)
    tied = s.interactions.assign(ts=s.interactions["ts"] // 50_000)  # many equal times
    shuffled = tied.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert _leave_last_out(tied)[1] == _leave_last_out(shuffled)[1]


def test_seeds_are_distinct_and_ties_are_ordered() -> None:
    entities = pd.DataFrame(
        {
            "entity_id": range(8),
            "domain": "film",
            "title": [f"t{i}" for i in range(8)],
            "creator": "c",
            "genre": "g",
        }
    )
    ratings = pd.DataFrame(
        {
            "user_id": 0,
            "entity_id": [7, 7, 6, 5, 4, 3, 2],
            "rating": [5.0, 5.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            "ts": range(7),
        }
    )
    graph = build_taste_graph_from_entities(entities)
    rec = Recommender.build_from_frames(ratings, entities, graph=graph)
    assert rec.top_items_for(0) == [7, 2, 3, 4, 5]


def _small_world(rows: list[tuple[int, float, int]], *, use_graph: bool = True) -> Recommender:
    """One user, three films by one director, ratings as (entity_id, rating, ts)."""
    entities = pd.DataFrame(
        {
            "entity_id": range(3),
            "domain": "film",
            "title": ["a", "b", "c"],
            "creator": "c",
            "genre": "g",
        }
    )
    ratings = pd.DataFrame(rows, columns=["entity_id", "rating", "ts"]).assign(user_id=0)
    graph = build_taste_graph_from_entities(entities)
    return Recommender.build_from_frames(ratings, entities, graph=graph, use_graph=use_graph)


def test_seeds_use_the_latest_rating() -> None:
    # The factors already did. A film loved once and disliked later is no favourite.
    rec = _small_world([(0, 5.0, 1), (1, 4.0, 2), (0, 1.0, 3)])
    assert rec.top_items_for(0) == [1, 0]


def test_only_the_graph_can_reach_an_unrated_item() -> None:
    rows = [(0, 5.0, 1), (1, 4.0, 2)]  # nobody has rated item 2
    assert [c.entity_id for c in _small_world(rows).recommend(0)] == [2]
    assert _small_world(rows, use_graph=False).recommend(0) == []


def test_compare_reports_baselines_on_the_same_split() -> None:
    s = generate_sources(seed=1729)
    rows = compare(s.interactions, clean_entities(s.entities))
    assert [r.variant for r in rows] == ["popular", "top_genre", "graph_off", "graph_on"]
    assert len({r.users_evaluated for r in rows}) == 1
    popular, _, graph_off, graph_on = rows
    assert min(graph_off.hits, graph_on.hits) > popular.hits
    assert all(r.not_in_train == 0 for r in rows)


def test_seed_sweep_counts_every_world() -> None:
    sweep = seed_sweep(3)
    assert sweep.graph_better + sweep.graph_same + sweep.graph_worse == sweep.seeds == 3
    assert set(sweep.recall) == {"popular", "top_genre", "graph_off", "graph_on"}
