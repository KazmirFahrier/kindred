"""TasteAgent: multi-turn refinement, grounding, tool recovery."""

from __future__ import annotations

import itertools
import json

from kindred.config import Settings
from kindred.llm.agent import TasteAgent
from kindred.llm.client import ScriptedClient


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


def test_any_genre_can_be_boosted_in_a_new_chat(
    settings: Settings, pipeline_result: object
) -> None:
    # Only the 25 most popular items used to be considered, so 7 of the 11 genres
    # gave no pick in the genre asked for.
    agent = _agent(settings)
    for genre in sorted(agent._known_genres):
        agent.handle("reset")
        reply = agent.handle(f"more {genre}", k=5)
        assert {agent._genre_of[r.entity_id] for r in reply.recommendations} == {genre}


def test_muting_genres_does_not_empty_the_list(
    settings: Settings, pipeline_result: object
) -> None:
    agent = _agent(settings)
    for genre in ("jazz", "comedy", "electronic", "ambient"):
        reply = agent.handle(f"less {genre}", k=5)
    assert len(reply.recommendations) == 5
    # Muting everything is possible, and the reply says so.
    for genre in agent._known_genres:
        reply = agent.handle(f"less {genre}", k=5)
    assert reply.recommendations == []
    assert "Nothing left fits" in reply.message


def test_changed_mind_replaces_the_pin(settings: Settings, pipeline_result: object) -> None:
    agent = _agent(settings)
    agent.handle("more noir and I like item:3")
    agent.handle("less noir, and I hate item:3")
    assert set(agent.memory.pinned) == {"mute:noir", "dislike:item:3"}


def test_pins_reach_the_prompt(settings: Settings, pipeline_result: object) -> None:
    prompts: list[str] = []

    class Recorder:
        def complete(self, system: str, user: str) -> str:
            prompts.append(user)
            return "not json"

    agent = TasteAgent.build(settings.warehouse_path, client=Recorder())
    agent.handle("more noir")
    assert "The user asked for: boost:noir." in prompts[0]


def test_rogue_model_does_not_stop_the_chat(settings: Settings, pipeline_result: object) -> None:
    bad = json.dumps({"picks": [{"entity_id": 10_000, "blurb": "nope"}]})
    agent = TasteAgent.build(settings.warehouse_path, client=ScriptedClient([bad, bad]))
    reply = agent.handle("I like item:1", k=5)
    assert len(reply.recommendations) == 5
    assert 10_000 not in {r.entity_id for r in reply.recommendations}


def test_real_tool_error_degrades_instead_of_crashing(  # type: ignore[no-untyped-def]
    settings: Settings, pipeline_result: object, monkeypatch, caplog
) -> None:
    agent = _agent(settings)

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("index file is locked")

    monkeypatch.setattr(agent._rec, "recommend_cold_start", broken)
    reply = agent.handle("more noir")
    assert reply.degraded is True
    assert caplog.text.count("index file is locked") >= 2  # logged, not hidden


def test_second_boost_is_heard_too(settings: Settings, pipeline_result: object) -> None:
    # Every boost added the same amount, so popularity decided between two of them:
    # in 36 of the 110 ordered pairs nothing came from the genre asked for last.
    agent = _agent(settings)
    for first, second in itertools.permutations(sorted(agent._known_genres), 2):
        agent.handle("reset")
        agent.handle(f"more {first}", k=5)
        reply = agent.handle(f"more {second}", k=5)
        genres = [agent._genre_of[r.entity_id] for r in reply.recommendations]
        assert genres[0] == second  # the latest request leads
        assert set(genres) == {first, second}


def test_unknown_item_is_reported_and_not_pinned(
    settings: Settings, pipeline_result: object
) -> None:
    agent = _agent(settings)
    reply = agent.handle("I like item:1 and item:99999")
    assert set(agent.memory.pinned) == {"like:item:1"}
    assert "I do not know item 99999." in reply.message


def test_picks_say_when_the_template_replaced_the_model(
    settings: Settings, pipeline_result: object
) -> None:
    refused = TasteAgent.build(settings.warehouse_path, client=ScriptedClient(["no", "no"]))
    assert all(r.fallback for r in refused.handle("more noir").recommendations)
    assert not any(r.fallback for r in _agent(settings).handle("more noir").recommendations)
