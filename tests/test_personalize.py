"""End-to-end personalization: retrieval -> LLM -> gate."""

from __future__ import annotations

import json

from kindred.config import Settings
from kindred.llm.client import LLMClientError, ScriptedClient
from kindred.llm.context import RecoDeps, build_context, build_context_from_deps
from kindred.llm.personalize import personalize


def test_template_client_produces_grounded_explanations(
    settings: Settings, pipeline_result: object
) -> None:
    recs = personalize(settings.warehouse_path, user_id=0, k=6)
    assert 1 <= len(recs) <= 6
    # Every explained item was on the whitelist and carries a reason + blurb.
    ctx = build_context(settings.warehouse_path, 0, k=6)
    for r in recs:
        assert r.entity_id in ctx.allowed_ids
        assert r.reason
        assert r.blurb


_INVENTED = json.dumps({"picks": [{"entity_id": 10_000, "blurb": "nope"}]})


def test_rogue_model_never_reaches_the_user(settings: Settings, pipeline_result: object) -> None:
    # A model that invents an item twice is dropped for the template: same picks,
    # plain wording, no error page.
    rogue = ScriptedClient([_INVENTED, _INVENTED])
    recs = personalize(settings.warehouse_path, user_id=0, client=rogue, k=6)
    plain = personalize(settings.warehouse_path, user_id=0, k=6)
    assert [(r.entity_id, r.blurb) for r in recs] == [(r.entity_id, r.blurb) for r in plain]
    assert len(recs) == 6
    # The reader of the result can tell that a model was asked and refused.
    assert all(r.fallback for r in recs)
    assert not any(r.fallback for r in plain)
    assert 10_000 not in {r.entity_id for r in recs}


def test_second_attempt_is_used_when_it_is_good(
    settings: Settings, pipeline_result: object
) -> None:
    ids = sorted(build_context(settings.warehouse_path, 0, k=3).allowed_ids)
    good = json.dumps({"picks": [{"entity_id": i, "blurb": f"model text {i}"} for i in ids]})
    recs = personalize(
        settings.warehouse_path, user_id=0, client=ScriptedClient([_INVENTED, good]), k=3
    )
    assert [r.blurb for r in recs] == [f"model text {i}" for i in ids]


def test_second_prompt_says_why_the_first_answer_was_refused(
    settings: Settings, pipeline_result: object
) -> None:
    prompts: list[str] = []

    class Recorder:
        def complete(self, system: str, user: str) -> str:
            assert "name no other title" in system  # the rule is stated up front
            prompts.append(user)
            return _INVENTED

    personalize(settings.warehouse_path, user_id=0, client=Recorder(), k=3)
    assert "refused" not in prompts[0]
    assert "refused: model recommended 1 item(s) not on the whitelist: [10000]" in prompts[1]


def test_provider_failure_falls_back(settings: Settings, pipeline_result: object) -> None:
    class Down:
        calls = 0

        def complete(self, system: str, user: str) -> str:
            self.calls += 1
            raise LLMClientError("timeout")

    down = Down()
    recs = personalize(settings.warehouse_path, user_id=0, client=down, k=4)
    assert len(recs) == 4
    assert down.calls == 2  # one try, one retry, then the template


def test_graph_reason_only_when_the_graph_scored_the_item(
    settings: Settings, pipeline_result: object
) -> None:
    # The reason must be something that moved the item up the list.
    deps = RecoDeps.build(settings.warehouse_path)
    for user_id in range(30):
        scored = {c.entity_id: c.graph_score for c in deps.recommender.recommend(user_id, k=10)}
        for e in build_context_from_deps(deps, user_id, k=10).evidence:
            assert e.reason.startswith("shares ") == (scored[e.entity_id] > 0)


def test_context_is_cross_domain(settings: Settings, pipeline_result: object) -> None:
    ctx = build_context(settings.warehouse_path, 0, k=8)
    domains = {e.domain for e in ctx.evidence}
    # The whitelist should span more than one domain for a typical user.
    assert len(domains) >= 2
