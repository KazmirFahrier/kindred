"""Regression tests for defects found during the second audit pass."""

from __future__ import annotations

import json

import pytest

from kindred.config import Settings
from kindred.llm.agent import TasteAgent
from kindred.llm.grounding import GroundingError, parse_and_gate
from kindred.recommend.recommender import Recommender


def test_intent_parser_word_boundaries(settings: Settings, pipeline_result: object) -> None:
    # 'piano' contains 'no', but must NOT be parsed as negative (A2).
    agent = TasteAgent.build(settings.warehouse_path)
    agent.handle("I like piano and jazz", k=3)
    assert "jazz" in agent.profile.boosted_genres
    assert "jazz" not in agent.profile.muted_genres


def test_regardless_does_not_mute(settings: Settings, pipeline_result: object) -> None:
    # 'regardless' contains 'less' — must not trigger a mute (A2).
    agent = TasteAgent.build(settings.warehouse_path)
    agent.handle("regardless, more folk", k=3)
    assert "folk" in agent.profile.boosted_genres
    assert "folk" not in agent.profile.muted_genres


def test_explicit_negation_still_mutes(settings: Settings, pipeline_result: object) -> None:
    agent = TasteAgent.build(settings.warehouse_path)
    agent.handle("less noir", k=3)
    assert "noir" in agent.profile.muted_genres


def test_unknown_user_falls_back_not_raises(
    settings: Settings, pipeline_result: object
) -> None:
    # Unknown user id must yield a cold-start baseline, not a ValueError (B2).
    rec = Recommender.build(settings.warehouse_path)
    result = rec.recommend(9_999_999, k=5)
    assert len(result) == 5
    assert all(c.source in {"graph", "popularity"} for c in result)


def test_api_unknown_user_is_not_500(settings: Settings, pipeline_result: object) -> None:
    from fastapi.testclient import TestClient

    from kindred.serve.app import create_app

    client = TestClient(create_app(settings.warehouse_path))
    resp = client.get("/recommend/9999999", params={"k": 5})
    assert resp.status_code == 200  # cold-start baseline, not a crash (C2)
    assert len(resp.json()["items"]) == 5


# ---- third audit pass ----------------------------------------------------


def test_gate_dedups_repeated_ids() -> None:
    # A model repeating an id must not double-surface the item (A3).
    raw = json.dumps({"picks": [{"entity_id": 3, "blurb": "a"}, {"entity_id": 3, "blurb": "b"}]})
    out = parse_and_gate(raw, allowed_ids={3})
    assert [(e.entity_id, e.blurb) for e in out] == [(3, "a")]


def test_gate_wraps_malformed_entity_id_as_grounding_error() -> None:
    # Untrusted model output must fail as GroundingError, not raw Value/TypeError (B3).
    for bad in ("abc", "3.5", None):
        raw = json.dumps({"picks": [{"entity_id": bad, "blurb": "x"}]})
        with pytest.raises(GroundingError):
            parse_and_gate(raw, allowed_ids={3})


def test_negative_k_is_clamped(settings: Settings, pipeline_result: object) -> None:
    # Negative k must not slice from the tail and return most of the catalogue (L4).
    rec = Recommender.build(settings.warehouse_path)
    assert rec.recommend(0, k=-3) == []
    assert rec.recommend(0, k=0) == []
