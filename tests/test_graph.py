"""Taste graph build, bridges and related-item queries."""

from __future__ import annotations

from kindred.config import Settings
from kindred.graph.build import build_taste_graph, cross_domain_bridges, graph_summary
from kindred.graph.related import related_items


def test_graph_has_items_creators_genres(settings: Settings, pipeline_result: object) -> None:
    graph = build_taste_graph(settings.warehouse_path)
    summary = graph_summary(graph)
    assert summary["items"] == 180
    assert summary["creators"] > 0
    assert summary["genres"] > 0
    assert summary["edges"] >= summary["items"]  # each item has >=1 edge


def test_cross_domain_bridges_exist(settings: Settings, pipeline_result: object) -> None:
    graph = build_taste_graph(settings.warehouse_path)
    bridges = cross_domain_bridges(graph)
    # The shared 'noir' genre and cross-domain creators guarantee bridges.
    assert len(bridges) > 0
    assert all(len(b.domains) >= 2 for b in bridges)


def test_related_items_cross_domain(settings: Settings, pipeline_result: object) -> None:
    graph = build_taste_graph(settings.warehouse_path)
    # Find any item that has a cross-domain related result.
    found = False
    for entity_id in range(180):
        results = related_items(graph, entity_id, cross_domain_only=True, limit=5)
        if results:
            assert all(r.reason.startswith("shares") for r in results)
            found = True
            break
    assert found, "expected at least one cross-domain related item"
