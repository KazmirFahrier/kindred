"""Transform stage.

Written as pure ``DataFrame -> DataFrame`` functions so the same logic runs on
pandas locally and translates directly to Spark DataFrame ops at scale (the
groupby/agg/join shapes are chosen to be Spark-portable). Keeping transforms
pure also makes them trivially unit-testable without any I/O.
"""

from __future__ import annotations

import pandas as pd


def clean_entities(entities: pd.DataFrame) -> pd.DataFrame:
    """Normalise types and strip whitespace on string keys."""
    out = entities.copy()
    out["entity_id"] = out["entity_id"].astype(int)
    out["domain"] = out["domain"].astype(str).str.strip().str.lower()
    out["creator"] = out["creator"].astype(str).str.strip()
    out["genre"] = out["genre"].astype(str).str.strip().str.lower()
    out["year"] = out["year"].astype(int)
    return out.sort_values("entity_id").reset_index(drop=True)


def build_item_popularity(interactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate interactions into per-item popularity + mean rating.

    Spark-portable shape: groupby(entity_id).agg(count, mean).
    """
    grouped = (
        interactions.groupby("entity_id")
        .agg(n_ratings=("rating", "size"), mean_rating=("rating", "mean"))
        .reset_index()
    )
    grouped["mean_rating"] = grouped["mean_rating"].astype(float).round(4)
    return grouped.sort_values("entity_id").reset_index(drop=True)


def build_user_genre_affinity(
    interactions: pd.DataFrame, entities: pd.DataFrame
) -> pd.DataFrame:
    """Join interactions to genres and compute each user's genre affinity.

    Spark-portable shape: join then groupby(user_id, genre).agg(mean, count).
    This conformed table is what the graph and the recommender both consume.
    """
    joined = interactions.merge(
        entities[["entity_id", "genre", "domain"]], on="entity_id", how="inner"
    )
    affinity = (
        joined.groupby(["user_id", "genre"])
        .agg(affinity=("rating", "mean"), support=("rating", "size"))
        .reset_index()
    )
    affinity["affinity"] = affinity["affinity"].astype(float).round(4)
    return affinity.sort_values(["user_id", "genre"]).reset_index(drop=True)
