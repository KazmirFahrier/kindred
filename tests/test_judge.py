"""Faithfulness judge, Cohen's kappa, and a mutation test."""

from __future__ import annotations

import json

from kindred.config import Settings
from kindred.llm.client import ScriptedClient
from kindred.llm.judge import (
    FaithfulnessJudge,
    OracleJudgeClient,
    cohens_kappa,
    oracle_verdict,
)
from kindred.llm.personalize import ExplainedRecommendation, personalize


def test_cohens_kappa_hand_values() -> None:
    # Perfect agreement.
    assert cohens_kappa(["g", "u", "g"], ["g", "u", "g"]) == 1.0
    # Total disagreement on a balanced 2-class split -> negative kappa.
    assert cohens_kappa(["g", "u"], ["u", "g"]) < 0.0
    # Single identical category is defined as perfect agreement.
    assert cohens_kappa(["g", "g"], ["g", "g"]) == 1.0


def test_oracle_detects_faithful_and_unfaithful() -> None:
    assert oracle_verdict("shares genre:noir", "a noir gem you'll love") == "grounded"
    assert oracle_verdict("shares genre:noir", "a sunny romcom") == "ungrounded"


def test_judge_agrees_with_oracle(settings: Settings, pipeline_result: object) -> None:
    recs = personalize(settings.warehouse_path, 0, k=6)
    report = FaithfulnessJudge(OracleJudgeClient()).judge(recs)
    assert report.n == len(recs)
    assert report.kappa_vs_oracle == 1.0  # oracle-mirroring judge fully agrees
    assert report.faithfulness_rate == 1.0  # TemplateClient blurbs are grounded


def test_mutation_unfaithful_blurb_is_caught() -> None:
    # Corrupt a blurb so it no longer reflects its reason; the oracle must flag it,
    # proving the judge measures faithfulness rather than rubber-stamping.
    recs = [
        ExplainedRecommendation(
            entity_id=1, title="t", domain="film", reason="shares genre:noir", blurb="noir!"
        ),
        ExplainedRecommendation(
            entity_id=2, title="t", domain="book", reason="shares genre:noir", blurb="a cheery poem"
        ),
    ]
    verdicts = [
        {"entity_id": 1, "verdict": "grounded"},
        {"entity_id": 2, "verdict": "grounded"},  # judge wrongly says grounded
    ]
    client = ScriptedClient([json.dumps({"verdicts": verdicts})])
    report = FaithfulnessJudge(client).judge(recs)
    # Judge said both grounded; oracle says item 2 is ungrounded -> disagreement,
    # so kappa drops below 1 and the discrepancy is visible.
    assert report.kappa_vs_oracle < 1.0
