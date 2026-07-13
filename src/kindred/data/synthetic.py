"""Deterministic multi-domain source generator.

Stands in for MovieLens (film), Last.fm (music) and Book-Crossing (book). Real
ingestion adapters would replace :func:`generate_sources` but land the *same*
canonical columns, so every downstream stage is dataset-agnostic.

Determinism is a hard requirement: given a seed, the byte content of every
parquet file is stable, so the evaluation harness measures the system rather
than measuring noise.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd

from kindred.data.schema import Domain

# Shared genre vocabulary. A handful of genres appear in more than one domain on
# purpose — that overlap is what lets the taste graph link, e.g., a "noir" film
# to a "noir" novel.
_GENRES: dict[Domain, tuple[str, ...]] = {
    Domain.FILM: ("noir", "sci-fi", "drama", "comedy", "thriller"),
    Domain.MUSIC: ("jazz", "electronic", "folk", "noir", "ambient"),
    Domain.BOOK: ("noir", "sci-fi", "literary", "fantasy", "thriller"),
}

# A few creators deliberately span domains (a director who also scored films, an
# author adapted to screen). Entity resolution in Phase 1 reconnects these.
_CROSS_DOMAIN_CREATORS: tuple[str, ...] = ("Rey Vance", "Ada Sorne", "Mio Kestrel")


@dataclass(frozen=True)
class SourceTables:
    entities: pd.DataFrame
    users: pd.DataFrame
    interactions: pd.DataFrame


def _make_entities(rng: random.Random, per_domain: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    next_id = 0
    for domain in Domain:
        genres = _GENRES[domain]
        for i in range(per_domain):
            # ~15% of items get a cross-domain creator to seed graph links.
            if rng.random() < 0.15:
                creator = rng.choice(_CROSS_DOMAIN_CREATORS)
            else:
                creator = f"{domain.value.title()}Creator{i % 7}"
            rows.append(
                {
                    "entity_id": next_id,
                    "domain": domain.value,
                    "title": f"{domain.value}-{i:04d}",
                    "creator": creator,
                    "year": 1970 + rng.randint(0, 55),
                    "genre": rng.choice(genres),
                }
            )
            next_id += 1
    return pd.DataFrame(rows)


def _make_users(rng: random.Random, n_users: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": list(range(n_users)),
            "signup_year": [2015 + rng.randint(0, 10) for _ in range(n_users)],
        }
    )


def _make_interactions(
    rng: random.Random, entities: pd.DataFrame, n_users: int, per_user: int
) -> pd.DataFrame:
    # Give each user a latent genre affinity so ratings are structured, not
    # uniform noise — recommendation quality is only meaningful if signal exists.
    all_genres = sorted({str(g) for g in entities["genre"].tolist()})
    ids_by_genre: dict[str, list[int]] = {
        g: entities.loc[entities["genre"] == g, "entity_id"].astype(int).tolist()
        for g in all_genres
    }
    rows: list[dict[str, object]] = []
    ts = 1_600_000_000
    for user_id in range(n_users):
        liked = rng.choice(all_genres)
        for _ in range(per_user):
            in_taste = rng.random() < 0.7
            genre = liked if in_taste else rng.choice(all_genres)
            entity_id = rng.choice(ids_by_genre[genre])
            base = 4.0 if in_taste else 2.0
            rating = min(5.0, max(1.0, base + rng.uniform(-1.0, 1.0)))
            ts += rng.randint(1, 5_000)
            rows.append(
                {
                    "user_id": user_id,
                    "entity_id": int(entity_id),
                    "rating": round(rating, 1),
                    "ts": ts,
                }
            )
    return pd.DataFrame(rows)


def generate_sources(
    seed: int,
    *,
    per_domain: int = 60,
    n_users: int = 120,
    per_user: int = 25,
) -> SourceTables:
    """Build deterministic film/music/book sources from a single seed."""
    rng = random.Random(seed)
    entities = _make_entities(rng, per_domain)
    users = _make_users(rng, n_users)
    interactions = _make_interactions(rng, entities, n_users, per_user)
    return SourceTables(entities=entities, users=users, interactions=interactions)
