"""Offline evaluation harness with a graph-on/off ablation.

Protocol: **leave-last-out**. For each user, the most recent interaction (by
``ts``) with a "liked" rating is held out as the single relevant test item; the
recommender is trained on everything else and asked to rank it back. Training on
a strict subset is the whole point — evaluating on data the model saw would
measure memorisation, not recommendation.

The ablation trains two recommenders — graph-on and graph-off — on identical
splits, so the taste graph's contribution is a measured delta rather than a
claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from kindred.graph.build import build_taste_graph_from_entities
from kindred.recommend import metrics
from kindred.recommend.recommender import Recommender
from kindred.warehouse_io import read_entities, read_interactions

LIKED_THRESHOLD = 4.0


@dataclass(frozen=True)
class EvalResult:
    variant: str
    users_evaluated: int
    recall_at_k: float
    ndcg_at_k: float
    coverage: float
    diversity: float
    k: int


def _leave_last_out(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """Return (train_frame, {user_id: held_out_item}) for liked last items."""
    test: dict[int, int] = {}
    drop_index: list[int] = []
    for user_id, group in interactions.groupby("user_id"):
        if len(group) < 2:
            continue
        last = group.sort_values("ts").iloc[-1]
        if float(last["rating"]) < LIKED_THRESHOLD:
            continue
        test[int(user_id)] = int(last["entity_id"])
        drop_index.append(int(last.name))
    train = interactions.drop(index=drop_index).reset_index(drop=True)
    return train, test


def evaluate(warehouse_path: Path, *, k: int = 10, use_graph: bool = True) -> EvalResult:
    interactions = read_interactions(warehouse_path)
    entities = read_entities(warehouse_path)
    train, test = _leave_last_out(interactions)

    graph = build_taste_graph_from_entities(entities)
    rec = Recommender.build_from_frames(train, entities, graph=graph, use_graph=use_graph)
    domain_of = {
        int(e): str(d) for e, d in zip(entities["entity_id"], entities["domain"], strict=True)
    }

    recalls: list[float] = []
    ndcgs: list[float] = []
    all_lists: list[list[int]] = []
    diversities: list[float] = []
    for user_id, held_out in test.items():
        ranked = [c.entity_id for c in rec.recommend(user_id, k=k)]
        relevant = {held_out}
        recalls.append(metrics.recall_at_k(ranked, relevant, k))
        ndcgs.append(metrics.ndcg_at_k(ranked, relevant, k))
        diversities.append(metrics.intra_list_diversity(ranked, domain_of))
        all_lists.append(ranked)

    n = max(len(test), 1)
    return EvalResult(
        variant="graph_on" if use_graph else "graph_off",
        users_evaluated=len(test),
        recall_at_k=round(sum(recalls) / n, 4),
        ndcg_at_k=round(sum(ndcgs) / n, 4),
        coverage=round(metrics.coverage(all_lists, len(entities)), 4),
        diversity=round(sum(diversities) / n, 4),
        k=k,
    )


def ablation(warehouse_path: Path, *, k: int = 10) -> list[EvalResult]:
    """Graph-on vs graph-off on identical splits."""
    return [
        evaluate(warehouse_path, k=k, use_graph=True),
        evaluate(warehouse_path, k=k, use_graph=False),
    ]
