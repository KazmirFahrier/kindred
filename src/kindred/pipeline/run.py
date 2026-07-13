"""End-to-end pipeline orchestrator.

Extract -> quality-gate -> transform -> load-to-lake -> build-warehouse. The
Airflow DAG in ``dags/`` calls these same functions as tasks, so "runs locally"
and "runs on Airflow" execute identical code.
"""

from __future__ import annotations

from dataclasses import dataclass

from kindred.config import Settings
from kindred.data.ingest import load_sources
from kindred.pipeline import etl, quality
from kindred.pipeline.lake import LakeStore
from kindred.pipeline.warehouse import build_warehouse, table_counts


@dataclass(frozen=True)
class RunResult:
    row_counts: dict[str, int]


def run_pipeline(settings: Settings) -> RunResult:
    """Execute the full pipeline and return warehouse row counts."""
    settings.ensure_dirs()
    lake = LakeStore(settings.lake_root)

    # 1. Extract (adapter chosen by env; synthetic by default).
    sources = load_sources(settings.seed)

    # 2. Quality-gate the raw sources (loud failure on contract violation).
    quality.validate_entities(sources.entities)
    quality.validate_users(sources.users)
    quality.validate_interactions(sources.interactions, sources.entities, sources.users)

    # 3. Transform.
    entities = etl.clean_entities(sources.entities)
    item_pop = etl.build_item_popularity(sources.interactions)
    affinity = etl.build_user_genre_affinity(sources.interactions, entities)

    # 4. Load conformed datasets to the lake (interactions partitioned by domain
    #    via an entity join to demonstrate partition-on-write).
    lake.write("entities", entities, partition_on="domain")
    lake.write("users", sources.users)
    lake.write("interactions", sources.interactions)
    lake.write("item_popularity", item_pop)
    lake.write("user_genre_affinity", affinity)

    # 5. Build the serving warehouse.
    build_warehouse(settings.warehouse_path, lake)

    return RunResult(row_counts=table_counts(settings.warehouse_path))
