"""Build the taste graph from the warehouse.

The graph is the structure that lets a recommendation cross domains: a film and
a novel that share a ``genre`` or a ``creator`` become two hops apart, so
"because you liked this noir film" can reach a noir book. NetworkX stands in for
Neo4j here — the node/edge model is identical, so swapping the backend is a
persistence concern, not a modelling one.

Node types:  item:<id>, creator:<name>, genre:<name>
Edge types:  MADE_BY (item->creator), IN_GENRE (item->genre)

Cross-domain entity resolution: a creator credited in more than one domain
becomes a single ``creator`` node, which is what physically links the domains.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import pandas as pd


def item_node(entity_id: int) -> str:
    return f"item:{entity_id}"


def creator_node(name: str) -> str:
    return f"creator:{name}"


def genre_node(genre: str) -> str:
    return f"genre:{genre}"


def build_taste_graph(warehouse_path: Path) -> nx.Graph:
    """Read entities from the warehouse and assemble an undirected taste graph."""
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        rows = con.execute(
            "SELECT entity_id, domain, title, creator, genre FROM entities"
        ).fetchall()
    finally:
        con.close()
    return _assemble(rows)


def build_taste_graph_from_entities(entities: pd.DataFrame) -> nx.Graph:
    """Assemble the graph from an in-memory entities frame (used by eval)."""
    rows = list(
        zip(
            entities["entity_id"],
            entities["domain"],
            entities["title"],
            entities["creator"],
            entities["genre"],
            strict=True,
        )
    )
    return _assemble(rows)


def _assemble(rows: list[tuple[Any, Any, Any, Any, Any]]) -> nx.Graph:
    graph: nx.Graph = nx.Graph()
    for entity_id, domain, title, creator, genre in rows:
        item = item_node(int(entity_id))
        graph.add_node(item, kind="item", domain=str(domain), title=str(title))

        cnode = creator_node(str(creator))
        if cnode not in graph:
            graph.add_node(cnode, kind="creator", domains=set())
        graph.nodes[cnode]["domains"].add(str(domain))
        graph.add_edge(item, cnode, kind="MADE_BY")

        gnode = genre_node(str(genre))
        if gnode not in graph:
            graph.add_node(gnode, kind="genre", domains=set())
        graph.nodes[gnode]["domains"].add(str(domain))
        graph.add_edge(item, gnode, kind="IN_GENRE")

    return graph


@dataclass(frozen=True)
class Bridge:
    """A creator or genre node that spans more than one domain."""

    node: str
    kind: str
    domains: tuple[str, ...]


def cross_domain_bridges(graph: nx.Graph) -> list[Bridge]:
    """Return creator/genre nodes that connect two or more domains.

    These bridges are exactly the paths a cross-domain recommendation travels,
    so surfacing them is both a sanity check and an explainability primitive.
    """
    bridges: list[Bridge] = []
    for node, data in graph.nodes(data=True):
        if data.get("kind") in {"creator", "genre"}:
            domains = data.get("domains", set())
            if len(domains) >= 2:
                bridges.append(
                    Bridge(node=node, kind=str(data["kind"]), domains=tuple(sorted(domains)))
                )
    return sorted(bridges, key=lambda b: b.node)


def graph_summary(graph: nx.Graph) -> dict[str, int]:
    """Small integer summary used by the CLI and asserted in tests."""
    kinds = {"item": 0, "creator": 0, "genre": 0}
    for _, data in graph.nodes(data=True):
        kind = str(data.get("kind", ""))
        if kind in kinds:
            kinds[kind] += 1
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "items": kinds["item"],
        "creators": kinds["creator"],
        "genres": kinds["genre"],
        "cross_domain_bridges": len(cross_domain_bridges(graph)),
    }
