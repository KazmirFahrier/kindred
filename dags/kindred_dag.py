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
        # Each task re-reads the settings and the source, because Airflow may run
        # tasks on different workers. The functions are the ones the CLI uses.
        from kindred.config import Settings
        from kindred.pipeline import run

        @task
        def extract_and_validate() -> None:
            run.extract(Settings.from_env())

        @task
        def transform_and_load() -> None:
            settings = Settings.from_env()
            run.load_lake(settings, run.extract(settings))

        @task
        def load_warehouse() -> None:
            run.load_warehouse(Settings.from_env())

        extract_and_validate() >> transform_and_load() >> load_warehouse()

    kindred_pipeline()
