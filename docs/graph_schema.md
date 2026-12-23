# Taste graph schema

Built by `src/kindred/graph/build.py` from the `entities` table. NetworkX today;
the node/edge model maps 1:1 onto Neo4j.

## Nodes

| node id | kind | attributes |
|---------|------|------------|
| `item:<entity_id>` | `item` | `domain`, `title` |
| `creator:<name>` | `creator` | `domains` (set of domains the creator appears in) |
| `genre:<name>` | `genre` | `domains` (set of domains the genre appears in) |

## Edges

| edge | kind | meaning |
|------|------|---------|
| `item -> creator` | `MADE_BY` | the work's creator |
| `item -> genre` | `IN_GENRE` | the work's genre |

## Why this shape

The graph exists to let a recommendation **cross domains**. Two works in
different domains that share a `creator` or a `genre` become two hops apart
(`item -> bridge -> item`), so "because you liked this noir film" can reach a
noir novel.

## Cross-domain bridges

A `creator` or `genre` node whose `domains` set has size ≥ 2 is a **bridge** —
literally the path a cross-domain recommendation travels. `cross_domain_bridges()`
returns them; they double as an explainability primitive: every related-item
result from `related.py` carries the bridge it traversed (e.g. `shares genre:noir`).

## Queries

- `related_items(graph, entity_id, cross_domain_only=?, limit=?)` — items two
  hops from a source, ranked by number of shared bridges, then items from another
  domain, then id. Each carries the reason it was surfaced. These are the grounding
  evidence for the LLM layer.
