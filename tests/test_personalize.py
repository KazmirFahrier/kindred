"""End-to-end personalization: retrieval -> LLM -> gate."""

from __future__ import annotations

import json

import pytest

from kindred.config import Settings
from kindred.llm.client import ScriptedClient
from kindred.llm.context import build_context
from kindred.llm.grounding import GroundingError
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


def test_rogue_model_is_blocked(settings: Settings, pipeline_result: object) -> None:
    # A model that invents an off-catalogue item must be rejected, not trusted.
    rogue = ScriptedClient([json.dumps({"picks": [{"entity_id": 10_000, "blurb": "nope"}]})])
    with pytest.raises(GroundingError):
        personalize(settings.warehouse_path, user_id=0, client=rogue, k=6)


def test_context_is_cross_domain(settings: Settings, pipeline_result: object) -> None:
    ctx = build_context(settings.warehouse_path, 0, k=8)
    domains = {e.domain for e in ctx.evidence}
    # The whitelist should span more than one domain for a typical user.
    assert len(domains) >= 2
