"""End-to-end pipeline + warehouse."""

from __future__ import annotations

from kindred.config import Settings
from kindred.pipeline.run import RunResult, run_pipeline


def test_pipeline_populates_all_tables(pipeline_result: RunResult) -> None:
    counts = pipeline_result.row_counts
    for name in (
        "entities",
        "users",
        "interactions",
        "item_popularity",
        "user_genre_affinity",
    ):
        assert counts[name] > 0, f"{name} is empty"


def test_pipeline_is_deterministic(settings: Settings) -> None:
    first = run_pipeline(settings).row_counts
    second = run_pipeline(settings).row_counts  # rerun replaces, not appends
    assert first == second


def test_entities_row_count_is_three_domains(pipeline_result: RunResult) -> None:
    # per_domain defaults to 60 across 3 domains.
    assert pipeline_result.row_counts["entities"] == 180
