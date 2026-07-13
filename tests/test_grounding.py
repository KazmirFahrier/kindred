"""The grounding gate must block anything off the whitelist."""

from __future__ import annotations

import json

import pytest

from kindred.llm.grounding import GroundingError, parse_and_gate


def test_valid_grounded_output_passes() -> None:
    raw = json.dumps({"picks": [{"entity_id": 3, "blurb": "great"}]})
    out = parse_and_gate(raw, allowed_ids={3, 4})
    assert [e.entity_id for e in out] == [3]


def test_ungrounded_item_rejected() -> None:
    raw = json.dumps({"picks": [{"entity_id": 999, "blurb": "hallucinated"}]})
    with pytest.raises(GroundingError, match="not on the whitelist"):
        parse_and_gate(raw, allowed_ids={3, 4})


def test_one_bad_item_rejects_whole_response() -> None:
    raw = json.dumps(
        {"picks": [{"entity_id": 3, "blurb": "ok"}, {"entity_id": 7, "blurb": "bad"}]}
    )
    with pytest.raises(GroundingError):
        parse_and_gate(raw, allowed_ids={3})


def test_malformed_json_rejected() -> None:
    with pytest.raises(GroundingError, match="not valid JSON"):
        parse_and_gate("{not json", allowed_ids={1})


def test_missing_picks_rejected() -> None:
    with pytest.raises(GroundingError, match="missing 'picks'"):
        parse_and_gate(json.dumps({"items": []}), allowed_ids={1})


def test_malformed_pick_rejected() -> None:
    with pytest.raises(GroundingError, match="malformed pick"):
        parse_and_gate(json.dumps({"picks": [{"entity_id": 1}]}), allowed_ids={1})
