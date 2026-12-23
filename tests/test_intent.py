"""Chat messages become likes and dislikes, clause by clause."""

from __future__ import annotations

import time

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
        ("I don't hate noir", ""),
        ("noir I don't hate", ""),
        ("noir isn't bad", ""),
        ("I wouldn't mind some noir", ""),
        ("noir I don't like", "-noir"),
        ("I don't like or love jazz", "-jazz"),
        ("noir not comedy", "-comedy"),
        ("not only noir but also jazz", "+noir +jazz"),
        ("not just noir", ""),
        ("I can't get enough noir", "+noir"),
        ("anything but noir", "-noir"),
        ("I'm tired of noir", "-noir"),
        ("I used to hate jazz but now I love it", ""),
        ("I used to love jazz, now more noir", "+noir"),
        ("more noir than comedy", "+noir"),
        ("I like jazz less than noir", "+jazz"),
        ("I don't want noir, I want jazz", "-noir +jazz"),
        ("I hate noir, play jazz", "-noir"),
        ("I hate noir and also jazz", "-noir -jazz"),
        ("jazz", ""),
        ("show me something", ""),
    ],
)
def test_parse_intent(text: str, expected: str) -> None:
    got = " ".join(("+" if m.liked else "-") + m.value for m in parse_intent(text, _GENRES))
    assert got == expected


@pytest.mark.parametrize("text", ["Reset please", "I'm not happy, reset", "stop and reset"])
def test_reset(text: str) -> None:
    assert wants_reset(text)


@pytest.mark.parametrize(
    "text", ["I like that preset", "do not reset", "Don\u2019t reset", "please never reset"]
)
def test_not_a_reset(text: str) -> None:
    assert not wants_reset(text)


def test_a_very_long_message_is_read_quickly() -> None:
    # The time used to grow with the square of the length: 35 s for this one.
    start = time.perf_counter()
    assert len(parse_intent("more noir " * 20_000, _GENRES)) == 20_000
    assert time.perf_counter() - start < 5
