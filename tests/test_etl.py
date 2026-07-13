"""Transform stage correctness."""

from __future__ import annotations

from kindred.data.synthetic import generate_sources
from kindred.pipeline import etl


def test_item_popularity_matches_raw_counts() -> None:
    s = generate_sources(seed=1729)
    pop = etl.build_item_popularity(s.interactions)
    # Total ratings across items equals total interactions.
    assert int(pop["n_ratings"].sum()) == len(s.interactions)
    assert pop["mean_rating"].between(1.0, 5.0).all()


def test_user_genre_affinity_covers_all_interacting_users() -> None:
    s = generate_sources(seed=1729)
    entities = etl.clean_entities(s.entities)
    affinity = etl.build_user_genre_affinity(s.interactions, entities)
    assert set(affinity["user_id"]) == set(s.interactions["user_id"])
    assert affinity["support"].min() >= 1


def test_clean_entities_is_deterministic_and_sorted() -> None:
    s = generate_sources(seed=1729)
    a = etl.clean_entities(s.entities)
    b = etl.clean_entities(s.entities)
    assert a.equals(b)
    assert list(a["entity_id"]) == sorted(a["entity_id"])
