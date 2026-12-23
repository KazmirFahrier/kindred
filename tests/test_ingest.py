"""Ingestion adapters map real formats onto the canonical schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from kindred.config import Settings
from kindred.data.ingest import load_canonical_csv, load_movielens, load_sources
from kindred.data.schema import ENTITY_COLUMNS, INTERACTION_COLUMNS
from kindred.pipeline import quality


def test_load_sources_defaults_to_synthetic(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("KINDRED_SOURCE", raising=False)
    src = load_sources(Settings.from_env())
    assert len(src.entities) == 180  # three synthetic domains


def test_unknown_source_stops_the_run(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # A typo must not silently produce synthetic data.
    monkeypatch.setenv("KINDRED_SOURCE", "movielnes")
    with pytest.raises(ValueError, match="movielnes"):
        load_sources(Settings.from_env())


def test_file_source_needs_an_existing_folder(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("KINDRED_SOURCE", "MovieLens")
    monkeypatch.delenv("KINDRED_DATA_DIR", raising=False)
    with pytest.raises(ValueError, match="KINDRED_DATA_DIR"):
        load_sources(Settings.from_env())
    monkeypatch.setenv("KINDRED_DATA_DIR", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="not a folder"):
        load_sources(Settings.from_env())
    monkeypatch.setenv("KINDRED_DATA_DIR", str(_write_movielens(tmp_path)))
    assert len(load_sources(Settings.from_env()).entities) == 3


def _write_movielens(tmp_path: Path) -> Path:
    (tmp_path / "movies.csv").write_text(
        "movieId,title,genres\n"
        "1,Toy Story (1995),Adventure|Animation\n"
        "2,Heat (1995),Action|Crime|Thriller\n"
        "3,Mystery Film,(no genres listed)\n"
    )
    (tmp_path / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n"
        "1,1,4.0,964982703\n"
        "1,2,5.0,964982931\n"
        "2,1,3.5,964982224\n"
        "2,3,0.5,964982225\n"  # half stars go down to 0.5
        "2,99,2.0,964982224\n"  # dangling movie -> must be dropped
    )
    return tmp_path


def test_movielens_maps_to_canonical(tmp_path: Path) -> None:
    src = load_movielens(_write_movielens(tmp_path))
    assert list(src.entities.columns) == list(ENTITY_COLUMNS)
    assert list(src.interactions.columns) == list(INTERACTION_COLUMNS)
    # Year parsed from the title, primary genre lower-cased.
    row = src.entities[src.entities["entity_id"] == 1].iloc[0]
    assert int(row["year"]) == 1995
    assert row["genre"] == "adventure"
    # The dangling movieId=99 interaction was dropped (referential integrity).
    assert 99 not in set(src.interactions["entity_id"])
    # Ratings arrive unchanged: 0.5 is not rounded up to 1.0.
    assert src.interactions["rating"].min() == 0.5
    # And the result passes the same quality gates as any other source.
    quality.validate_entities(src.entities)
    quality.validate_interactions(src.interactions, src.entities, src.users)


def test_canonical_csv_roundtrip(tmp_path: Path) -> None:
    from kindred.data.synthetic import generate_sources

    s = generate_sources(seed=1729)
    s.entities.to_csv(tmp_path / "entities.csv", index=False)
    s.users.to_csv(tmp_path / "users.csv", index=False)
    s.interactions.to_csv(tmp_path / "interactions.csv", index=False)

    loaded = load_canonical_csv(tmp_path)
    assert len(loaded.entities) == len(s.entities)
    assert len(loaded.interactions) == len(s.interactions)
