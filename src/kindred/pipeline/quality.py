"""Data-quality gates.

Philosophy carried across the project: **failures must be loud.** A quality
gate raises :class:`DataQualityError` and aborts the run rather than letting bad
data flow downstream where it would silently corrupt recommendations. There is
no "warn and continue" path.
"""

from __future__ import annotations

import pandas as pd

from kindred.data.schema import (
    ENTITY_COLUMNS,
    INTERACTION_COLUMNS,
    RATING_MAX,
    RATING_MIN,
    USER_COLUMNS,
    Domain,
)


class DataQualityError(Exception):
    """Raised when a dataset violates its contract."""


def _require_columns(frame: pd.DataFrame, expected: tuple[str, ...], name: str) -> None:
    missing = [c for c in expected if c not in frame.columns]
    if missing:
        raise DataQualityError(f"{name}: missing columns {missing}")


def _require_non_empty(frame: pd.DataFrame, name: str) -> None:
    if len(frame) == 0:
        raise DataQualityError(f"{name}: empty dataset")


def _require_no_nulls(frame: pd.DataFrame, name: str) -> None:
    null_cols = [c for c in frame.columns if bool(frame[c].isna().any())]
    if null_cols:
        raise DataQualityError(f"{name}: null values in {null_cols}")


def _require_unique(frame: pd.DataFrame, key: str, name: str) -> None:
    if bool(frame[key].duplicated().any()):
        raise DataQualityError(f"{name}: duplicate keys on '{key}'")


def validate_entities(entities: pd.DataFrame) -> None:
    _require_columns(entities, ENTITY_COLUMNS, "entities")
    _require_non_empty(entities, "entities")
    _require_no_nulls(entities, "entities")
    _require_unique(entities, "entity_id", "entities")
    # Same normalisation as etl.clean_entities, so " Film " is still a film.
    found = set(entities["domain"].astype(str).str.strip().str.lower())
    unknown = sorted(found - {d.value for d in Domain})
    if unknown:
        raise DataQualityError(f"entities: unknown domain(s) {unknown[:5]}")


def validate_users(users: pd.DataFrame) -> None:
    _require_columns(users, USER_COLUMNS, "users")
    _require_non_empty(users, "users")
    _require_no_nulls(users, "users")
    _require_unique(users, "user_id", "users")


def validate_interactions(
    interactions: pd.DataFrame, entities: pd.DataFrame, users: pd.DataFrame
) -> None:
    _require_columns(interactions, INTERACTION_COLUMNS, "interactions")
    _require_non_empty(interactions, "interactions")
    _require_no_nulls(interactions, "interactions")

    ratings = interactions["rating"].astype(float)
    if bool(((ratings < RATING_MIN) | (ratings > RATING_MAX)).any()):
        raise DataQualityError(
            f"interactions: ratings outside [{RATING_MIN}, {RATING_MAX}]"
        )

    # Referential integrity — every interaction must point at a real entity/user.
    unknown_entities = set(interactions["entity_id"]) - set(entities["entity_id"])
    if unknown_entities:
        raise DataQualityError(
            f"interactions: {len(unknown_entities)} entity_id(s) not in entities"
        )
    unknown_users = set(interactions["user_id"]) - set(users["user_id"])
    if unknown_users:
        raise DataQualityError(
            f"interactions: {len(unknown_users)} user_id(s) not in users"
        )
