# Data contract

Every stage of the pipeline agrees on these tables. The column tuples live in
`src/kindred/data/schema.py`; the quality gates in `src/kindred/pipeline/quality.py`
enforce them and **abort the run** on any violation.

## `entities`
One row per work across all three domains.

| column | type | rules |
|--------|------|-------|
| `entity_id` | int | unique, non-null |
| `domain` | str | one of `film`, `music`, `book` (checked, ignoring case and spaces) |
| `title` | str | non-null |
| `creator` | str | non-null; may be shared across domains (cross-domain resolution) |
| `year` | int | non-null |
| `genre` | str | non-null; vocabulary partially shared across domains |

Partitioned on `domain` when written to the lake.

## `users`
| column | type | rules |
|--------|------|-------|
| `user_id` | int | unique, non-null |
| `signup_year` | int | non-null |

## `interactions`
One row per user–item rating event.

| column | type | rules |
|--------|------|-------|
| `user_id` | int | must exist in `users` (referential integrity) |
| `entity_id` | int | must exist in `entities` (referential integrity) |
| `rating` | float | in `[0.5, 5.0]`; MovieLens uses half stars, kept as they are |
| `ts` | int | unix seconds |

## Derived tables

### `item_popularity`
`groupby(entity_id) -> n_ratings, mean_rating`. Spark-portable aggregation.

### `user_genre_affinity`
`interactions ⋈ entities` then `groupby(user_id, genre) -> affinity, support`.
For analysts: the graph reads `entities` and the recommender reads `interactions`.

## Warehouse view

### `enriched_interactions`
`interactions ⋈ entities` — a denormalised convenience view exposing
`domain, genre, creator, title` alongside each rating.
