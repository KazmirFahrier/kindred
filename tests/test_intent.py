"""Chat messages become likes and dislikes, clause by clause."""

from __future__ import annotations

import pytest

from kindred.llm.intent import parse_intent, wants_reset

_GENRES = {"noir", "jazz", "comedy", "folk", "sci-fi", "rock and roll", "film noir"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("more noir", "+noir"),
        ("less noir", "-noir"),
        ("more noir but less comedy", "+noir -comedy"),
        ("more noir less comedy", "+noir -comedy"),
        ("I like noir, not comedy", "+noir -comedy"),
        ("no, I love jazz", "+jazz"),
        ("I don't like noir", "-noir"),
        ("I don\u2019t like noir", "-noir"),  # the apostrophe a phone types
        ("I never want noir", "-noir"),
        ("no more noir", "-noir"),
        ("noir is not for me", "-noir"),
        ("I like piano and jazz", "+jazz"),
        ("I hate noir, folk and comedy", "-noir -folk -comedy"),
        ("I like item:3 but not item:4", "+3 -4"),
        ("I love rock and roll", "+rock and roll"),
        ("more film noir", "+film noir"),
        ("I like Sci-Fi!", "+sci-fi"),
        ("I'm not sure, maybe folk", ""),  # "not" was about something else
        ("jazz", ""),
        ("show me something", ""),
    ],
)
def test_parse_intent(text: str, expected: str) -> None:
    got = " ".join(("+" if m.liked else "-") + m.value for m in parse_intent(text, _GENRES))
    assert got == expected


def test_reset_is_a_whole_word() -> None:
    assert wants_reset("Reset please")
    assert not wants_reset("I like that preset")
