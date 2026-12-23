"""DuckDB serving warehouse.

Builds analyst-facing tables and views directly from the lake's parquet shards.
DuckDB reads the same glob paths a Spark/Trino cluster would, so the SQL here is
representative of a production serving layer rather than a toy.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from kindred.pipeline.lake import LakeStore

# Datasets the warehouse expects to find in the lake.
_TABLES: tuple[str, ...] = (
    "entities",
    "users",
    "interactions",
    "item_popularity",
    "user_genre_affinity",
)


def build_warehouse(warehouse_path: Path, lake: LakeStore) -> None:
    """(Re)build the DuckDB warehouse from lake parquet.

    Idempotent: any existing file is replaced so a rebuild is a pure function of
    the lake contents.
    """
    if warehouse_path.exists():
        warehouse_path.unlink()
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(warehouse_path))
    try:
        for name in _TABLES:
            glob = lake.glob_path(name)
            con.execute(
                f"CREATE TABLE {name} AS SELECT * FROM read_parquet(?, hive_partitioning=true)",
                [glob],
            )
        # A convenience view for analysts. The recommender and graph read the tables.
        con.execute(
            """
            CREATE VIEW enriched_interactions AS
            SELECT i.user_id, i.entity_id, i.rating, i.ts,
                   e.domain, e.genre, e.creator, e.title
            FROM interactions i
            JOIN entities e USING (entity_id)
            """
        )
    finally:
        con.close()


def table_counts(warehouse_path: Path) -> dict[str, int]:
    """Return row counts per table — used by the run summary and tests."""
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        counts: dict[str, int] = {}
        for name in _TABLES:
            row = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()
            counts[name] = int(row[0]) if row is not None else 0
        return counts
    finally:
        con.close()
