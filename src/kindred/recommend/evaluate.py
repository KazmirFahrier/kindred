"""Offline evaluation harness: baselines plus a graph-on/off ablation.

Protocol: **leave-last-out over first exposures**. For each user, keep the first
time they meet each item, hold out the last of those if it was "liked", train on
the rest and ask the recommender to rank the held-out item back.

First exposures matter. A recommender never returns an item the user has already
rated, so if the held-out item also sits in the user's own history it can never
be a hit, whatever the model does. Repeat ratings used to cause exactly that for
29 of 47 test users (see AUDIT.md fourth pass, H2).

Every variant is scored on the identical split, so each difference is a measured
delta. Two rules with no machine learning set the bar: the most popular unseen
items, and the most popular unseen items in the user's most-rated genre.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from kindred.data.synthetic import generate_sources
from kindred.graph.build import build_taste_graph_from_entities
from kindred.pipeline.etl import clean_entities
from kindred.recommend import metrics
from kindred.recommend.recommender import Recommender
from kindred.warehouse_io import read_entities, read_interactions

LIKED_THRESHOLD = 4.0

Ranker = Callable[[int], list[int]]


@dataclass(frozen=True)
class EvalResult:
    variant: str
    users_evaluated: int
    recall_at_k: float
    ndcg_at_k: float
    coverage: float
    diversity: float
    k: int
    hits: int
    # Held-out items with no rating in train. The factors and both rules cannot
    # return them; the graph can, because it links items by creator and genre.
    not_in_train: int


@dataclass(frozen=True)
class SeedSweep:
    """Pooled results over many generated worlds."""

    seeds: int
    users: int
    recall: dict[str, float]
    graph_better: int
    graph_same: int
    graph_worse: int


def _first_exposures(interactions: pd.DataFrame) -> pd.DataFrame:
    """Keep the first time each user meets each item.

    ``entity_id`` and ``rating`` are extra sort keys, so that equal timestamps are
    ordered the same way on every machine and for any row order.
    """
    return (
        interactions.sort_values(["ts", "entity_id", "rating"])
        .drop_duplicates(["user_id", "entity_id"], keep="first")
        .reset_index(drop=True)
    )


def _leave_last_out(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """Return (train_frame, {user_id: held_out_item}) for liked last items."""
    ordered = _first_exposures(interactions)
    test: dict[int, int] = {}
    drop_index: list[int] = []
    for user_id, group in ordered.groupby("user_id"):
        if len(group) < 2:
            continue
        last = group.iloc[-1]
        if float(last["rating"]) < LIKED_THRESHOLD:
            continue
        test[int(user_id)] = int(last["entity_id"])
        drop_index.append(int(last.name))
    train = ordered.drop(index=drop_index).reset_index(drop=True)
    return train, test


# ---- rankers --------------------------------------------------------------


def _popular_ranker(train: pd.DataFrame, k: int) -> Ranker:
    counts = train.groupby("entity_id").size()
    order = [int(i) for i in sorted(counts.index, key=lambda i: (-int(counts[i]), int(i)))]
    seen = train.groupby("user_id")["entity_id"].agg(set).to_dict()
    return lambda user_id: [i for i in order if i not in seen[user_id]][:k]


def _top_genre_ranker(train: pd.DataFrame, entities: pd.DataFrame, k: int) -> Ranker:
    genre_of = {
        int(e): str(g) for e, g in zip(entities["entity_id"], entities["genre"], strict=True)
    }
    favourite: dict[int, str] = {}
    for user_id, group in train.groupby("user_id"):
        genres = [genre_of[int(i)] for i in group["entity_id"]]
        favourite[int(user_id)] = min(set(genres), key=lambda g: (-genres.count(g), g))
    popular = _popular_ranker(train, len(genre_of))
    return lambda user_id: [i for i in popular(user_id) if genre_of[i] == favourite[user_id]][:k]


def _model_ranker(
    train: pd.DataFrame, entities: pd.DataFrame, k: int, *, use_graph: bool
) -> Ranker:
    graph = build_taste_graph_from_entities(entities)
    rec = Recommender.build_from_frames(train, entities, graph=graph, use_graph=use_graph)
    return lambda user_id: [c.entity_id for c in rec.recommend(user_id, k=k)]


# ---- scoring --------------------------------------------------------------


def _score(
    variant: str,
    ranker: Ranker,
    train: pd.DataFrame,
    test: dict[int, int],
    entities: pd.DataFrame,
    k: int,
) -> EvalResult:
    domain_of = {
        int(e): str(d) for e, d in zip(entities["entity_id"], entities["domain"], strict=True)
    }
    known = {int(i) for i in train["entity_id"].unique()}
    recalls: list[float] = []
    ndcgs: list[float] = []
    all_lists: list[list[int]] = []
    diversities: list[float] = []
    for user_id, held_out in test.items():
        ranked = ranker(user_id)
        relevant = {held_out}
        recalls.append(metrics.recall_at_k(ranked, relevant, k))
        ndcgs.append(metrics.ndcg_at_k(ranked, relevant, k))
        diversities.append(metrics.intra_list_diversity(ranked, domain_of))
        all_lists.append(ranked)

    n = max(len(test), 1)
    return EvalResult(
        variant=variant,
        users_evaluated=len(test),
        recall_at_k=round(sum(recalls) / n, 4),
        ndcg_at_k=round(sum(ndcgs) / n, 4),
        coverage=round(metrics.coverage(all_lists, len(entities)), 4),
        diversity=round(sum(diversities) / n, 4),
        k=k,
        hits=round(sum(recalls)),
        not_in_train=sum(1 for item in test.values() if item not in known),
    )


def compare(interactions: pd.DataFrame, entities: pd.DataFrame, *, k: int = 10) -> list[EvalResult]:
    """Score both baselines and both model variants on one split."""
    train, test = _leave_last_out(interactions)
    rankers = {
        "popular": _popular_ranker(train, k),
        "top_genre": _top_genre_ranker(train, entities, k),
        "graph_off": _model_ranker(train, entities, k, use_graph=False),
        "graph_on": _model_ranker(train, entities, k, use_graph=True),
    }
    return [_score(name, ranker, train, test, entities, k) for name, ranker in rankers.items()]


def evaluate(warehouse_path: Path, *, k: int = 10, use_graph: bool = True) -> EvalResult:
    entities = read_entities(warehouse_path)
    train, test = _leave_last_out(read_interactions(warehouse_path))
    ranker = _model_ranker(train, entities, k, use_graph=use_graph)
    return _score("graph_on" if use_graph else "graph_off", ranker, train, test, entities, k)


def ablation(warehouse_path: Path, *, k: int = 10) -> list[EvalResult]:
    """Graph-on vs graph-off on identical splits."""
    return [
        evaluate(warehouse_path, k=k, use_graph=True),
        evaluate(warehouse_path, k=k, use_graph=False),
    ]


def seed_sweep(n_seeds: int, *, k: int = 10) -> SeedSweep:
    """Repeat the comparison on ``n_seeds`` generated worlds (seeds 0, 1, ...).

    One world has a few dozen test users, so a difference of one or two hits is
    noise. Pooling many worlds shows whether the graph's effect repeats.
    """
    hits: dict[str, int] = {}
    users = better = same = worse = 0
    for seed in range(n_seeds):
        sources = generate_sources(seed)
        rows = compare(sources.interactions, clean_entities(sources.entities), k=k)
        by_name = {row.variant: row for row in rows}
        for name, row in by_name.items():
            hits[name] = hits.get(name, 0) + row.hits
        users += rows[0].users_evaluated
        delta = by_name["graph_on"].hits - by_name["graph_off"].hits
        better += delta > 0
        same += delta == 0
        worse += delta < 0
    return SeedSweep(
        seeds=n_seeds,
        users=users,
        recall={name: round(h / max(users, 1), 4) for name, h in hits.items()},
        graph_better=better,
        graph_same=same,
        graph_worse=worse,
    )
