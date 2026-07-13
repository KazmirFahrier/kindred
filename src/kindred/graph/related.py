"""Graph queries: find related items and explain *why* they're related.

These are the primitives the LLM layer (Phase 4) will call as tools. Each result
carries the connecting path, so a recommendation can always be grounded in an
explicit graph reason rather than an LLM assertion.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from kindred.graph.build import item_node


@dataclass(frozen=True)
class RelatedItem:
    entity_id: int
    domain: str
    title: str
    reason: str  # e.g. "shares creator:Ada Sorne" or "shares genre:noir"


def _bridge_reason(graph: nx.Graph, bridge: str) -> str:
    kind = str(graph.nodes[bridge].get("kind", "node"))
    label = bridge.split(":", 1)[1]
    return f"shares {kind}:{label}"


def related_items(
    graph: nx.Graph, entity_id: int, *, limit: int = 10, cross_domain_only: bool = False
) -> list[RelatedItem]:
    """Return items two hops from ``entity_id`` (item -> bridge -> item).

    Results are ranked by how many distinct bridges they share with the source,
    then by entity_id for determinism.
    """
    source = item_node(entity_id)
    if source not in graph:
        raise KeyError(f"entity {entity_id} not in graph")
    source_domain = str(graph.nodes[source].get("domain", ""))

    # Collect candidate items and the bridges connecting them to the source.
    scores: dict[int, int] = {}
    reasons: dict[int, str] = {}
    for bridge in graph.neighbors(source):
        reason = _bridge_reason(graph, bridge)
        for neighbor in graph.neighbors(bridge):
            if neighbor == source or graph.nodes[neighbor].get("kind") != "item":
                continue
            nid = int(neighbor.split(":", 1)[1])
            ndomain = str(graph.nodes[neighbor].get("domain", ""))
            if cross_domain_only and ndomain == source_domain:
                continue
            scores[nid] = scores.get(nid, 0) + 1
            reasons.setdefault(nid, reason)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    out: list[RelatedItem] = []
    for nid, _ in ranked:
        node = graph.nodes[item_node(nid)]
        out.append(
            RelatedItem(
                entity_id=nid,
                domain=str(node.get("domain", "")),
                title=str(node.get("title", "")),
                reason=reasons[nid],
            )
        )
    return out
