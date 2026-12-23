"""The grounding gate must block anything off the whitelist."""

from __future__ import annotations

import json

import pytest

from kindred.llm.grounding import GroundingError, parse_and_gate


def test_valid_grounded_output_passes() -> None:
    raw = json.dumps(
        {"picks": [{"entity_id": 3, "blurb": "great"}, {"entity_id": 4, "blurb": "good"}]}
    )
    out = parse_and_gate(raw, allowed_ids={3, 4})
    assert [e.entity_id for e in out] == [3, 4]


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


def test_left_out_item_rejected() -> None:
    raw = json.dumps({"picks": [{"entity_id": 3, "blurb": "ok"}]})
    with pytest.raises(GroundingError, match="left out 1"):
        parse_and_gate(raw, allowed_ids={3, 4})
    with pytest.raises(GroundingError, match="left out 2"):
        parse_and_gate(json.dumps({"picks": []}), allowed_ids={3, 4})


@pytest.mark.parametrize(
    "entity_id",
    ["Infinity", "1e999", "NaN", "3.9", "true", '"3"', pytest.param("9" * 5000, id="long")],
)
def test_only_real_integers_are_ids(entity_id: str) -> None:
    # Written as raw JSON because json.dumps would refuse or change some of these.
    raw = f'{{"picks": [{{"entity_id": {entity_id}, "blurb": "x"}}]}}'
    with pytest.raises(GroundingError):
        parse_and_gate(raw, allowed_ids={1, 3})


def test_deep_nesting_is_a_grounding_error() -> None:
    with pytest.raises(GroundingError):
        parse_and_gate("[" * 200_000, allowed_ids={1})


@pytest.mark.parametrize("blurb", [None, 7, "", "   "])
def test_blurb_must_be_text(blurb: object) -> None:
    # str(None) used to reach the user as the word "None".
    raw = json.dumps({"picks": [{"entity_id": 3, "blurb": blurb}]})
    with pytest.raises(GroundingError, match="malformed pick"):
        parse_and_gate(raw, allowed_ids={3})


def test_blurb_may_not_name_another_catalogue_item() -> None:
    titles = {3: "Alien 3", 4: "Alien", 5: "Heat"}

    def gate(blurb: str) -> list[int]:
        raw = json.dumps({"picks": [{"entity_id": 3, "blurb": blurb}]})
        return [e.entity_id for e in parse_and_gate(raw, {3}, title_of=titles)]

    assert gate("Alien 3 is a dark one") == [3]  # its own title, which contains another
    assert gate("Heated and tense") == [3]  # part of a word is not a title
    with pytest.raises(GroundingError, match="names another item"):
        gate("Skip this and watch Heat instead")
