"""End-to-end pipeline orchestrator.

Extract -> quality-gate -> transform -> load-to-lake -> build-warehouse. The
Airflow DAG in ``dags/`` calls these same functions as tasks, so "runs locally"
and "runs on Airflow" execute identical code.
"""

from __future__ import annotations

from dataclasses import dataclass

from kindred.config import Settings
from kindred.data.ingest import load_sources
from kindred.data.synthetic import SourceTables
from kindred.pipeline import etl, quality
from kindred.pipeline.lake import LakeStore
from kindred.pipeline.warehouse import build_warehouse, table_counts


@dataclass(frozen=True)
class RunResult:
    row_counts: dict[str, int]


def extract(settings: Settings) -> SourceTables:
    """Load the configured source and quality-gate it (loud failure on violation)."""
    sources = load_sources(settings)
    quality.validate_entities(sources.entities)
    quality.validate_users(sources.users)
    quality.validate_interactions(sources.interactions, sources.entities, sources.users)
    return sources


def load_lake(settings: Settings, sources: SourceTables) -> None:
    """Transform the sources and write every conformed dataset to the lake."""
    settings.ensure_dirs()
    lake = LakeStore(settings.lake_root)
    entities = etl.clean_entities(sources.entities)
    # Entities are partitioned by domain; the other datasets are single files.
    lake.write("entities", entities, partition_on="domain")
    lake.write("users", sources.users)
    lake.write("interactions", sources.interactions)
    lake.write("item_popularity", etl.build_item_popularity(sources.interactions))
    lake.write(
        "user_genre_affinity", etl.build_user_genre_affinity(sources.interactions, entities)
    )


def load_warehouse(settings: Settings) -> dict[str, int]:
    """Build the serving warehouse from the lake and return its row counts."""
    build_warehouse(settings.warehouse_path, LakeStore(settings.lake_root))
    return table_counts(settings.warehouse_path)


def run_pipeline(settings: Settings) -> RunResult:
    """Execute the full pipeline and return warehouse row counts."""
    load_lake(settings, extract(settings))
    return RunResult(row_counts=load_warehouse(settings))
