"""Airflow DAG for the kindred pipeline.

The DAG is deliberately thin: each task delegates to the same library functions
the local runner and the tests call, so there is exactly one implementation of
the pipeline. Import is guarded so the repo (and CI) does not require Airflow to
be installed just to lint the rest of the codebase.
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:  # pragma: no cover - exercised only in an Airflow environment
    from airflow.decorators import dag, task
except ImportError:  # pragma: no cover
    dag = None  # type: ignore[assignment]
    task = None  # type: ignore[assignment]


if dag is not None:  # pragma: no cover

    @dag(
        schedule="@daily",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
        tags=["kindred", "recsys"],
    )
    def kindred_pipeline():  # type: ignore[no-untyped-def]
        from kindred.config import Settings
        from kindred.data.synthetic import generate_sources
        from kindred.pipeline import etl, quality
        from kindred.pipeline.lake import LakeStore
        from kindred.pipeline.warehouse import build_warehouse

        @task
        def extract_and_validate() -> None:
            s = generate_sources(Settings.from_env().seed)
            quality.validate_entities(s.entities)
            quality.validate_users(s.users)
            quality.validate_interactions(s.interactions, s.entities, s.users)

        @task
        def transform_and_load() -> None:
            settings = Settings.from_env()
            settings.ensure_dirs()
            lake = LakeStore(settings.lake_root)
            s = generate_sources(settings.seed)
            entities = etl.clean_entities(s.entities)
            lake.write("entities", entities, partition_on="domain")
            lake.write("users", s.users)
            lake.write("interactions", s.interactions)
            lake.write("item_popularity", etl.build_item_popularity(s.interactions))
            lake.write(
                "user_genre_affinity",
                etl.build_user_genre_affinity(s.interactions, entities),
            )

        @task
        def load_warehouse() -> None:
            settings = Settings.from_env()
            build_warehouse(settings.warehouse_path, LakeStore(settings.lake_root))

        extract_and_validate() >> transform_and_load() >> load_warehouse()

    kindred_pipeline()
