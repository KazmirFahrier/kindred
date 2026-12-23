"""Hybrid recommender: collaborative filtering + graph + popularity.

The ranked output is the **grounding whitelist**: in Phase 4 the LLM may only
surface items that appear here, so recommendation *quality* and recommendation
*safety* share one source of truth.

Signals:
* **CF** — predicted rating from the SVD factors (``embeddings.factorize``).
* **Graph** — items linked to the user's favourites via shared creator/genre
  bridges (``graph.related``), which is what produces cross-domain suggestions.
* **Popularity** — a weak prior, and the primary signal for cold-start users
  who have no factors yet.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import networkx as nx
import pandas as pd

from kindred.embeddings.factorize import Factorization, factorize_frame
from kindred.graph.build import build_taste_graph
from kindred.graph.related import related_items
from kindred.warehouse_io import read_entities, read_interactions

# Graph evidence per request: how many favourites seed the walk, and how many
# related items each seed contributes. The explanation layer reuses the second
# number so it can only cite links that were actually scored.
SEEDS_PER_USER = 5
RELATED_PER_SEED = 10


@dataclass(frozen=True)
class Candidate:
    entity_id: int
    score: float
    source: str  # the signal that added most: "cf" | "graph" | "popularity"
    domain: str
    graph_score: float = 0.0  # 0 means the graph did not contribute to this pick


class _Scored(NamedTuple):
    """One item before ranking. Lighter than ``Candidate``: a request makes one per
    catalogue item and keeps only ``k``."""

    entity_id: int
    score: float
    source: str
    graph_score: float


@dataclass(frozen=True)
class _Weights:
    cf: float = 1.0
    graph: float = 0.5
    popularity: float = 0.1


class Recommender:
    def __init__(
        self,
        factors: Factorization,
        graph: nx.Graph,
        *,
        domain_of: dict[int, str],
        popularity: dict[int, float],
        seen: dict[int, set[int]],
        top_items: dict[int, list[int]],
        use_graph: bool = True,
        weights: _Weights | None = None,
    ) -> None:
        self._factors = factors
        self._graph = graph
        self._domain_of = domain_of
        self._popularity = popularity
        self._seen = seen
        self._top_items = top_items
        self._use_graph = use_graph
        self._w = weights or _Weights()
        self._all_items = list(factors.item_ids)
        self._user_id_set = set(factors.user_ids)

    # ---- construction -----------------------------------------------------

    @classmethod
    def build(cls, warehouse_path: Path, *, use_graph: bool = True) -> Recommender:
        """Build from the warehouse (uses all interactions)."""
        return cls.build_from_frames(
            read_interactions(warehouse_path),
            read_entities(warehouse_path),
            graph=build_taste_graph(warehouse_path),
            use_graph=use_graph,
        )

    @classmethod
    def build_from_frames(
        cls,
        interactions: pd.DataFrame,
        entities: pd.DataFrame,
        *,
        graph: nx.Graph,
        use_graph: bool = True,
    ) -> Recommender:
        """Build from in-memory frames — the path the eval harness uses so it
        can train on a strict subset of interactions."""
        factors = factorize_frame(interactions)
        domain_of = {
            int(e): str(d)
            for e, d in zip(entities["entity_id"], entities["domain"], strict=True)
        }
        counts = interactions.groupby("entity_id").size()
        max_n = float(counts.max()) or 1.0
        popularity = {int(e): float(n) / max_n for e, n in counts.items()}
        seen: dict[int, set[int]] = {}
        top_items: dict[int, list[int]] = {}
        for user_id, group in interactions.groupby("user_id"):
            uid = int(user_id)
            seen[uid] = {int(i) for i in group["entity_id"]}
            # entity_id as second key: ratings tie often, and pandas' default sort
            # orders ties differently on different processors.
            # A repeated item counts with its latest rating, as it does in the factors.
            latest = group.sort_values(["ts", "rating"]).drop_duplicates(
                "entity_id", keep="last"
            )
            ranked = latest.sort_values(["rating", "entity_id"], ascending=[False, True])
            favourites = ranked["entity_id"].head(SEEDS_PER_USER)
            top_items[uid] = [int(i) for i in favourites]
        return cls(
            factors,
            graph,
            domain_of=domain_of,
            popularity=popularity,
            seen=seen,
            top_items=top_items,
            use_graph=use_graph,
        )

    def top_items_for(self, user_id: int) -> list[int]:
        """The user's highest-rated items — graph seeds for explanations."""
        return list(self._top_items.get(user_id, []))

    # ---- scoring ----------------------------------------------------------

    def _cf_scores(self, user_id: int, exclude: set[int]) -> dict[int, float]:
        predicted = self._factors.predict_all(user_id).tolist()
        scores = {
            item_id: float(score)
            for item_id, score in zip(self._all_items, predicted, strict=True)
            if item_id not in exclude
        }
        return _min_max_normalize(scores)

    def _graph_scores(self, seed_items: list[int], exclude: set[int]) -> dict[int, float]:
        raw: dict[int, float] = {}
        for seed in seed_items:
            try:
                related = related_items(self._graph, seed, limit=RELATED_PER_SEED)
            except KeyError:
                continue
            for rank, item in enumerate(related):
                if item.entity_id in exclude:
                    continue
                raw[item.entity_id] = raw.get(item.entity_id, 0.0) + 1.0 / (rank + 1)
        return _scale_to_max(raw)

    def _combine(self, cf: dict[int, float], graph: dict[int, float]) -> list[_Scored]:
        combined: list[_Scored] = []
        for item_id in set(cf) | set(graph):
            cf_part = self._w.cf * cf.get(item_id, 0.0)
            graph_part = self._w.graph * graph.get(item_id, 0.0)
            pop_part = self._w.popularity * self._popularity.get(item_id, 0.0)
            combined.append(
                _Scored(
                    entity_id=item_id,
                    score=cf_part + graph_part + pop_part,
                    # Compare what each signal added, after its weight.
                    source="graph" if graph_part > cf_part else "cf",
                    graph_score=graph.get(item_id, 0.0),
                )
            )
        return combined

    # ---- public API -------------------------------------------------------

    def recommend(self, user_id: int, k: int = 10) -> list[Candidate]:
        """Ranked candidate whitelist for a user.

        An unknown ``user_id`` (no factors) is not an error — it is the
        cold-start case, so we fall back to the popularity baseline rather than
        raising (see AUDIT.md second pass, B2/C2).
        """
        if not self.knows(user_id):
            return self.recommend_cold_start([], k=k)
        exclude = self._seen.get(user_id, set())
        cf = self._cf_scores(user_id, exclude)
        graph = (
            self._graph_scores(self._top_items.get(user_id, []), exclude)
            if self._use_graph
            else {}
        )
        return self._rank(self._combine(cf, graph), k)

    def recommend_cold_start(self, liked_item_ids: list[int], k: int = 10) -> list[Candidate]:
        """Ranked whitelist for a brand-new user with no factors.

        Leans on the graph (from the items they said they liked) plus a
        popularity prior — the standard cold-start path.
        """
        exclude = set(liked_item_ids)
        graph = self._graph_scores(liked_item_ids, exclude) if self._use_graph else {}
        scored: list[_Scored] = []
        for item_id in set(graph) | set(self._popularity):
            if item_id in exclude:
                continue
            g = graph.get(item_id, 0.0)
            p = self._popularity.get(item_id, 0.0)
            scored.append(
                _Scored(
                    entity_id=item_id,
                    score=self._w.graph * g + self._w.popularity * p,
                    source="graph" if g > 0 else "popularity",
                    graph_score=g,
                )
            )
        return self._rank(scored, k)

    def knows(self, user_id: int) -> bool:
        """False means :meth:`recommend` answers with the popular items."""
        return user_id in self._user_id_set

    @property
    def catalogue_size(self) -> int:
        return len(self._domain_of)

    def _rank(self, scored: list[_Scored], k: int) -> list[Candidate]:
        # Clamp: a negative k must not slice from the tail and return most of the
        # catalogue (see AUDIT.md third pass, L4).
        k = max(k, 0)
        top = heapq.nsmallest(k, scored, key=lambda s: (-s.score, s.entity_id))
        return [
            Candidate(
                entity_id=s.entity_id,
                score=round(s.score, 6),
                source=s.source,
                domain=self._domain_of.get(s.entity_id, ""),
                graph_score=s.graph_score,
            )
            for s in top
        ]


def _scale_to_max(scores: dict[int, float]) -> dict[int, float]:
    """Divide by the largest value, so every linked item keeps some graph score.

    Min-max scaling would set the weakest link to 0, the same as no link at all.
    """
    if not scores:
        return {}
    top = max(scores.values())
    return {k: v / top for k, v in scores.items()}


def _min_max_normalize(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 0.0 for k in scores}
    span = hi - lo
    return {k: (v - lo) / span for k, v in scores.items()}
