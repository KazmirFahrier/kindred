"""Grounded retrieval context.

Assembles the *evidence* an LLM is allowed to speak about for one user: the
recommender's ranked whitelist, each item annotated with a concrete reason: a
shared creator/genre bridge when the taste graph added to that item's score, or
otherwise the collaborative signal. This is the "R" in RAG — the model phrases these facts, it
does not source them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from kindred.graph.build import build_taste_graph
from kindred.graph.related import related_items
from kindred.recommend.recommender import RELATED_PER_SEED, Recommender
from kindred.warehouse_io import read_entities


@dataclass(frozen=True)
class Evidence:
    entity_id: int
    title: str
    domain: str
    reason: str


@dataclass(frozen=True)
class GroundedContext:
    user_id: int
    evidence: list[Evidence]
    # Every catalogue title, so the gate can spot a blurb that talks about an
    # item other than its own.
    title_of: dict[int, str] = field(default_factory=dict)
    # Standing preferences from a chat, e.g. "boost:noir". Empty for user requests.
    preferences: tuple[str, ...] = ()

    @property
    def allowed_ids(self) -> set[int]:
        return {e.entity_id for e in self.evidence}


@dataclass(frozen=True)
class RecoDeps:
    """Expensive-to-build objects, assembled once and reused across requests."""

    recommender: Recommender
    graph: nx.Graph
    title_of: dict[int, str]

    @classmethod
    def build(cls, warehouse_path: Path) -> RecoDeps:
        entities = read_entities(warehouse_path)
        title_of = {
            int(e): str(t)
            for e, t in zip(entities["entity_id"], entities["title"], strict=True)
        }
        return cls(
            recommender=Recommender.build(warehouse_path),
            graph=build_taste_graph(warehouse_path),
            title_of=title_of,
        )


def build_context(warehouse_path: Path, user_id: int, *, k: int = 8) -> GroundedContext:
    """Convenience path: build deps then a context (used by CLI/tests)."""
    return build_context_from_deps(RecoDeps.build(warehouse_path), user_id, k=k)


def build_context_from_deps(deps: RecoDeps, user_id: int, *, k: int = 8) -> GroundedContext:
    recommender = deps.recommender
    candidates = recommender.recommend(user_id, k=k)
    title_of = deps.title_of

    # Build a map of graph reasons from the user's favourite items so a
    # graph-sourced candidate can cite the actual bridge it travelled.
    graph = deps.graph
    reason_of: dict[int, str] = {}
    for seed in recommender.top_items_for(user_id):
        try:
            for rel in related_items(graph, seed, limit=RELATED_PER_SEED):
                reason_of.setdefault(rel.entity_id, rel.reason)
        except KeyError:
            continue

    collaborative_reason = "matches your latent taste profile (collaborative signal)"
    evidence: list[Evidence] = []
    for cand in candidates:
        # Cite a graph bridge only if the graph added to this item's score;
        # otherwise the link would be true but not a reason for the pick.
        reason = (
            reason_of.get(cand.entity_id, collaborative_reason)
            if cand.graph_score > 0
            else collaborative_reason
        )
        evidence.append(
            Evidence(
                entity_id=cand.entity_id,
                title=title_of.get(cand.entity_id, f"item-{cand.entity_id}"),
                domain=cand.domain,
                reason=reason,
            )
        )
    return GroundedContext(user_id=user_id, evidence=evidence, title_of=title_of)
