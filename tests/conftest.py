"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from kindred.config import Settings
from kindred.pipeline.run import RunResult, run_pipeline


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        lake_root=tmp_path / "lake",
        warehouse_path=tmp_path / "warehouse" / "kindred.duckdb",
        seed=1729,
    )


@pytest.fixture()
def pipeline_result(settings: Settings) -> RunResult:
    return run_pipeline(settings)
