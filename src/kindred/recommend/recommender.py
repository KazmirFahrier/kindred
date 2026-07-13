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

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from kindred.embeddings.factorize import Factorization, factorize_frame
from kindred.graph.build import build_taste_graph
from kindred.graph.related import related_items
from kindred.warehouse_io import read_entities, read_interactions


@dataclass(frozen=True)
class Candidate:
    entity_id: int
    score: float
    source: str  # "cf" | "graph" | "popularity"
    domain: str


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
            ranked = group.sort_values("rating", ascending=False)["entity_id"]
            top_items[uid] = [int(i) for i in ranked.head(5)]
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
        scores: dict[int, float] = {}
        for item_id in self._all_items:
            if item_id in exclude:
                continue
            scores[item_id] = self._factors.predict(user_id, item_id)
        return _min_max_normalize(scores)

    def _graph_scores(self, seed_items: list[int], exclude: set[int]) -> dict[int, float]:
        raw: dict[int, float] = {}
        for seed in seed_items:
            try:
                related = related_items(self._graph, seed, limit=10)
            except KeyError:
                continue
            for rank, item in enumerate(related):
                if item.entity_id in exclude:
                    continue
                raw[item.entity_id] = raw.get(item.entity_id, 0.0) + 1.0 / (rank + 1)
        return _min_max_normalize(raw)

    def _combine(
        self, cf: dict[int, float], graph: dict[int, float]
    ) -> dict[tuple[int, str], float]:
        combined: dict[int, float] = {}
        source: dict[int, str] = {}
        for item_id in set(cf) | set(graph):
            cf_s = cf.get(item_id, 0.0)
            graph_s = graph.get(item_id, 0.0) if self._use_graph else 0.0
            pop_s = self._popularity.get(item_id, 0.0)
            combined[item_id] = (
                self._w.cf * cf_s + self._w.graph * graph_s + self._w.popularity * pop_s
            )
            source[item_id] = "graph" if graph_s > cf_s else "cf"
        return {(i, source[i]): s for i, s in combined.items()}

    # ---- public API -------------------------------------------------------

    def recommend(self, user_id: int, k: int = 10) -> list[Candidate]:
        """Ranked candidate whitelist for a user.

        An unknown ``user_id`` (no factors) is not an error — it is the
        cold-start case, so we fall back to the popularity baseline rather than
        raising (see AUDIT.md second pass, B2/C2).
        """
        if user_id not in self._user_id_set:
            return self.recommend_cold_start([], k=k)
        exclude = self._seen.get(user_id, set())
        cf = self._cf_scores(user_id, exclude)
        graph = (
            self._graph_scores(self._top_items.get(user_id, []), exclude)
            if self._use_graph
            else {}
        )
        scored = self._combine(cf, graph)
        return self._rank(scored, k)

    def recommend_cold_start(self, liked_item_ids: list[int], k: int = 10) -> list[Candidate]:
        """Ranked whitelist for a brand-new user with no factors.

        Leans on the graph (from the items they said they liked) plus a
        popularity prior — the standard cold-start path.
        """
        exclude = set(liked_item_ids)
        graph = self._graph_scores(liked_item_ids, exclude) if self._use_graph else {}
        scored: dict[tuple[int, str], float] = {}
        for item_id in set(graph) | set(self._popularity):
            if item_id in exclude:
                continue
            g = graph.get(item_id, 0.0)
            p = self._popularity.get(item_id, 0.0)
            scored[(item_id, "graph" if g > 0 else "popularity")] = (
                self._w.graph * g + self._w.popularity * p
            )
        return self._rank(scored, k)

    def _rank(self, scored: dict[tuple[int, str], float], k: int) -> list[Candidate]:
        # Clamp: a negative k must not slice from the tail and return most of the
        # catalogue (see AUDIT.md third pass, L4).
        k = max(k, 0)
        ordered = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0][0]))
        return [
            Candidate(
                entity_id=item_id,
                score=round(score, 6),
                source=source,
                domain=self._domain_of.get(item_id, ""),
            )
            for (item_id, source), score in ordered[:k]
        ]


def _min_max_normalize(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 0.0 for k in scores}
    span = hi - lo
    return {k: (v - lo) / span for k, v in scores.items()}
