"""Source ingestion adapters.

The pipeline is dataset-agnostic: every adapter emits the same canonical
``SourceTables`` (entities / users / interactions), so nothing downstream knows
which source is live. Three adapters ship:

* ``synthetic`` — the deterministic multi-domain generator (default; needs no
  data on disk and demonstrates the cross-domain taste graph).
* ``csv`` — reads canonical ``entities.csv`` / ``users.csv`` /
  ``interactions.csv`` from a directory, so real data can be dropped in as-is.
* ``movielens`` — parses the standard MovieLens ``movies.csv`` + ``ratings.csv``
  (film domain), proving a real public dataset maps onto the canonical schema.

Selection is by env: ``KINDRED_SOURCE`` in {synthetic, csv, movielens} and
``KINDRED_DATA_DIR`` for the file-backed adapters, both read by ``Settings``. An
unknown source or a missing folder stops the run with a clear message.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from kindred.config import Settings
from kindred.data.schema import Domain
from kindred.data.synthetic import SourceTables, generate_sources


def load_sources(settings: Settings) -> SourceTables:
    """Load the configured source, or stop with a message that says what is wrong.

    There is no fallback: a misspelt source or a missing folder used to give
    synthetic data without a word, which looks like success.
    """
    if settings.source == "synthetic":
        return generate_sources(settings.seed)
    adapters = {"csv": load_canonical_csv, "movielens": load_movielens}
    if settings.source not in adapters:
        known = ", ".join(["synthetic", *adapters])
        raise ValueError(f"KINDRED_SOURCE={settings.source!r} is not one of: {known}")
    if settings.data_dir is None:
        raise ValueError(f"KINDRED_SOURCE={settings.source} needs KINDRED_DATA_DIR to be set")
    if not settings.data_dir.is_dir():
        raise FileNotFoundError(f"KINDRED_DATA_DIR={settings.data_dir} is not a folder")
    return adapters[settings.source](settings.data_dir)


def load_canonical_csv(data_dir: Path) -> SourceTables:
    """Read canonical entities/users/interactions CSVs from ``data_dir``."""
    entities = pd.read_csv(data_dir / "entities.csv")
    users = pd.read_csv(data_dir / "users.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")
    return SourceTables(entities=entities, users=users, interactions=interactions)


def load_movielens(data_dir: Path) -> SourceTables:
    """Parse MovieLens ``movies.csv`` + ``ratings.csv`` into canonical tables.

    Download (ml-latest-small, ~1 MB):
        https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
    then point ``KINDRED_DATA_DIR`` at the unzipped folder.
    """
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    # movies.csv: movieId,title,genres (genres are pipe-separated; take the first)
    def _year(title: str) -> int:
        # Titles look like "Toy Story (1995)"; default to 0 when absent.
        if title.endswith(")") and "(" in title:
            frag = title.rsplit("(", 1)[1].rstrip(")")
            return int(frag) if frag.isdigit() else 0
        return 0

    def _first_genre(genres: str) -> str:
        first = str(genres).split("|", 1)[0].strip().lower()
        return first if first and first != "(no genres listed)" else "unknown"

    entities = pd.DataFrame(
        {
            "entity_id": movies["movieId"].astype(int),
            "domain": Domain.FILM.value,
            "title": movies["title"].astype(str),
            # MovieLens has no creator; use the primary genre as a stand-in node
            # so the graph still has a non-genre bridge to resolve on.
            "creator": movies["genres"].map(_first_genre).map(lambda g: f"studio:{g}"),
            "year": movies["title"].map(_year).astype(int),
            "genre": movies["genres"].map(_first_genre),
        }
    )

    users = pd.DataFrame({"user_id": sorted(ratings["userId"].astype(int).unique())})
    users["signup_year"] = 2015

    interactions = pd.DataFrame(
        {
            "user_id": ratings["userId"].astype(int),
            "entity_id": ratings["movieId"].astype(int),
            "rating": ratings["rating"].astype(float),
            "ts": ratings["timestamp"].astype(int),
        }
    )
    # Keep only interactions whose movie survived parsing (referential integrity).
    valid = set(entities["entity_id"])
    interactions = interactions[interactions["entity_id"].isin(valid)].reset_index(drop=True)
    return SourceTables(entities=entities, users=users, interactions=interactions)
