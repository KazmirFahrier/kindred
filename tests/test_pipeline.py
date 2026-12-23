"""End-to-end pipeline + warehouse."""

from __future__ import annotations

import hashlib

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


def test_lake_files_are_byte_stable(settings: Settings) -> None:
    def digest() -> dict[str, str]:
        root = settings.lake_root
        return {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*.parquet"))
        }

    run_pipeline(settings)
    first = digest()
    run_pipeline(settings)
    assert first == digest()  # same names and same bytes
    assert len(first) == 7  # entities in 3 partitions, 4 single files


def test_entities_row_count_is_three_domains(pipeline_result: RunResult) -> None:
    # per_domain defaults to 60 across 3 domains.
    assert pipeline_result.row_counts["entities"] == 180
