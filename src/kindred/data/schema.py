"""Canonical schema shared across the pipeline, warehouse and graph.

Three domains — film, music, book — are normalised into one ``entities`` table
so cross-domain taste can be modelled. This mirrors how a real deployment would
land MovieLens (film), Last.fm (music) and Book-Crossing (book) into a single
conformed layer.
"""

from __future__ import annotations

from enum import Enum
from typing import Final


class Domain(str, Enum):
    FILM = "film"
    MUSIC = "music"
    BOOK = "book"


# Column contracts. Kept as plain tuples so the warehouse, quality gates and
# tests all reference one source of truth instead of stringly-typed literals.
ENTITY_COLUMNS: Final[tuple[str, ...]] = (
    "entity_id",
    "domain",
    "title",
    "creator",
    "year",
    "genre",
)

USER_COLUMNS: Final[tuple[str, ...]] = (
    "user_id",
    "signup_year",
)

INTERACTION_COLUMNS: Final[tuple[str, ...]] = (
    "user_id",
    "entity_id",
    "rating",
    "ts",
)

# 0.5 because MovieLens rates in half stars. Clipping them to 1.0 changed the data
# without saying so.
RATING_MIN: Final[float] = 0.5
RATING_MAX: Final[float] = 5.0
