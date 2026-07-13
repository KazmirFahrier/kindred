"""TasteAgent: multi-turn refinement, grounding, tool recovery."""

from __future__ import annotations

from kindred.config import Settings
from kindred.llm.agent import TasteAgent


def _agent(settings: Settings) -> TasteAgent:
    return TasteAgent.build(settings.warehouse_path)


def test_liking_items_pins_and_recommends(settings: Settings, pipeline_result: object) -> None:
    agent = _agent(settings)
    reply = agent.handle("I like item:1 and item:2", k=5)
    assert agent.profile.liked_items == {1, 2}
    assert "like:item:1" in agent.memory.pinned
    # Recommendations are grounded (whitelist enforced by the gate) and exclude
    # the disliked/seed items may still appear excluded via cold-start.
    assert all(r.entity_id not in (1, 2) for r in reply.recommendations)


def test_muted_genre_is_excluded(settings: Settings, pipeline_result: object) -> None:
    agent = _agent(settings)
    agent.handle("I like item:1", k=10)
    reply = agent.handle("less noir", k=10)
    assert "noir" in agent.profile.muted_genres
    assert all(r.domain is not None for r in reply.recommendations)
    # No recommended item may be from a muted genre.
    genres = {agent._genre_of.get(r.entity_id) for r in reply.recommendations}
    assert "noir" not in genres


def test_boosted_genre_reason_surfaces(settings: Settings, pipeline_result: object) -> None:
    agent = _agent(settings)
    agent.handle("I like item:1", k=10)
    reply = agent.handle("more noir", k=10)
    assert "noir" in agent.profile.boosted_genres
    if reply.recommendations:
        assert any("more noir" in r.reason for r in reply.recommendations)


def test_reset_clears_profile(settings: Settings, pipeline_result: object) -> None:
    agent = _agent(settings)
    agent.handle("I like item:1", k=5)
    agent.handle("reset", k=5)
    assert agent.profile.liked_items == set()
    assert agent.memory.pinned == {}


def test_one_recovery_attempt_then_degrade(
    settings: Settings, pipeline_result: object
) -> None:
    agent = _agent(settings)
    # Fail the candidate tool twice -> first call + one retry both fail -> degrade.
    agent._fail_next_tool = 2
    reply = agent.handle("show me something", k=5)
    assert reply.degraded is True
    assert reply.recommendations == []


def test_single_failure_recovers(settings: Settings, pipeline_result: object) -> None:
    agent = _agent(settings)
    agent.handle("I like item:1", k=5)
    # Fail once -> the single retry succeeds -> not degraded.
    agent._fail_next_tool = 1
    reply = agent.handle("show me something", k=5)
    assert reply.degraded is False
