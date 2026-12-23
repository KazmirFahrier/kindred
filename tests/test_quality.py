"""Quality gates must fail loudly on contract violations."""

from __future__ import annotations

import pandas as pd
import pytest

from kindred.data.synthetic import generate_sources
from kindred.pipeline import quality


def test_valid_sources_pass() -> None:
    s = generate_sources(seed=1729)
    quality.validate_entities(s.entities)
    quality.validate_users(s.users)
    quality.validate_interactions(s.interactions, s.entities, s.users)


def test_null_entity_rejected() -> None:
    s = generate_sources(seed=1729)
    broken = s.entities.copy()
    broken.loc[0, "title"] = None
    with pytest.raises(quality.DataQualityError, match="null"):
        quality.validate_entities(broken)


def test_out_of_range_rating_rejected() -> None:
    s = generate_sources(seed=1729)
    broken = s.interactions.copy()
    broken.loc[0, "rating"] = 99.0
    with pytest.raises(quality.DataQualityError, match="ratings outside"):
        quality.validate_interactions(broken, s.entities, s.users)


def test_orphan_interaction_rejected() -> None:
    s = generate_sources(seed=1729)
    broken = s.interactions.copy()
    broken.loc[0, "entity_id"] = 10_000_000
    with pytest.raises(quality.DataQualityError, match="not in entities"):
        quality.validate_interactions(broken, s.entities, s.users)


def test_unknown_domain_rejected() -> None:
    s = generate_sources(seed=1729)
    broken = s.entities.copy()
    broken.loc[0, "domain"] = "game"
    with pytest.raises(quality.DataQualityError, match="unknown domain"):
        quality.validate_entities(broken)
    broken.loc[0, "domain"] = " Film "  # cleaned up later, so not an error
    quality.validate_entities(broken)


def test_duplicate_entity_id_rejected() -> None:
    s = generate_sources(seed=1729)
    dup = pd.concat([s.entities, s.entities.iloc[[0]]], ignore_index=True)
    with pytest.raises(quality.DataQualityError, match="duplicate"):
        quality.validate_entities(dup)
