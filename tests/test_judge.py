"""Faithfulness judge, Cohen's kappa, and a mutation test."""

from __future__ import annotations

import json

import pytest

from kindred.config import Settings
from kindred.llm.client import ScriptedClient
from kindred.llm.judge import (
    FaithfulnessJudge,
    JudgeError,
    OracleJudgeClient,
    cohens_kappa,
    oracle_verdict,
)
from kindred.llm.personalize import ExplainedRecommendation, personalize


def test_cohens_kappa_hand_values() -> None:
    # Perfect agreement.
    assert cohens_kappa(["g", "u", "g"], ["g", "u", "g"]) == 1.0
    # Total disagreement on a balanced 2-class split: (0 - 0.5) / (1 - 0.5).
    assert cohens_kappa(["g", "u"], ["u", "g"]) == -1.0


def test_cohens_kappa_is_undefined_for_a_single_label() -> None:
    # Both raters always say "g": chance alone explains the agreement, so 1.0
    # would look like a result and is not one.
    assert cohens_kappa(["g", "g"], ["g", "g"]) is None
    assert cohens_kappa([], []) is None


def test_oracle_detects_faithful_and_unfaithful() -> None:
    assert oracle_verdict("shares genre:noir", "a noir gem you'll love") == "grounded"
    assert oracle_verdict("shares genre:noir", "a sunny romcom") == "ungrounded"


def test_template_blurbs_are_grounded(settings: Settings, pipeline_result: object) -> None:
    recs = personalize(settings.warehouse_path, 0, k=6)
    report = FaithfulnessJudge(OracleJudgeClient()).judge(recs)
    assert report.n == len(recs)
    assert report.faithfulness_rate == 1.0  # TemplateClient copies the reason in
    assert report.kappa_vs_oracle is None  # one label only, so kappa says nothing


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
    # so kappa drops to 0 (no better than chance) and the discrepancy is visible.
    assert report.kappa_vs_oracle == 0.0


_ONE = [
    ExplainedRecommendation(
        entity_id=1, title="t", domain="film", reason="shares genre:noir", blurb="noir!"
    )
]


def _answer(entity_id: object, verdict: object) -> str:
    return json.dumps({"verdicts": [{"entity_id": entity_id, "verdict": verdict}]})


def test_judge_label_may_differ_in_case() -> None:
    # "Grounded" used to count as ungrounded and take the rate to 0.
    report = FaithfulnessJudge(ScriptedClient([_answer(1, " Grounded ")])).judge(_ONE)
    assert report.faithfulness_rate == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        json.dumps({"verdicts": "all grounded"}),
        json.dumps({"verdicts": []}),  # no verdict for the item
        json.dumps({"verdicts": ["grounded"]}),
        _answer(2, "grounded"),  # an item nobody asked about
        _answer("1", "grounded"),
        _answer(1, "mostly grounded"),
        _answer(1, None),
    ],
)
def test_unusable_judge_answer_is_never_a_score(bad: str) -> None:
    # Asked once more, then an error: the blurbs are not blamed for it.
    good = _answer(1, "grounded")
    assert FaithfulnessJudge(ScriptedClient([bad, good])).judge(_ONE).faithfulness_rate == 1.0
    with pytest.raises(JudgeError, match="two attempts"):
        FaithfulnessJudge(ScriptedClient([bad, bad])).judge(_ONE)
