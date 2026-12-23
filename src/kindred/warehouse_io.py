"""Thin read helpers over the DuckDB warehouse.

Kept separate from the pipeline's *write* path so downstream components
(embeddings, recommender, eval) depend only on reading conformed tables — they
never reach back into raw sources.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


def read_interactions(warehouse_path: Path) -> pd.DataFrame:
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        return con.execute(
            "SELECT user_id, entity_id, rating, ts FROM interactions "
            "ORDER BY user_id, ts, entity_id, rating"
        ).fetch_df()
    finally:
        con.close()


def read_entities(warehouse_path: Path) -> pd.DataFrame:
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        return con.execute(
            "SELECT entity_id, domain, title, creator, genre FROM entities ORDER BY entity_id"
        ).fetch_df()
    finally:
        con.close()
