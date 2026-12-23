"""Read likes and dislikes out of one chat message.

Rules, not a model. The unit is a *mention* (a known genre or ``item:<id>``) and
the sentiment that governs it, so one message can hold opposite wishes: "more
noir but less comedy" boosts one and mutes the other.

How sentiment is assigned:

* a mention takes the nearest sentiment word before it in its clause, or the
  first one after it ("noir is not for me");
* a negator cancels the positive word it governs ("don't like", "no more");
* a clause with a mention but no sentiment word continues the previous clause
  ("I like noir and jazz", "I hate noir, folk and comedy").

Anything subtler than this is a job for a model with a fixed output schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["genre", "item"]


@dataclass(frozen=True)
class Mention:
    kind: Kind
    value: str  # genre name, or the item id as text
    liked: bool


# Phones type a curly apostrophe; without this, "don\u2019t like" reads as "like".
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'"})

# Whole words only: "piano" contains "no" and "regardless" contains "less"
# (see AUDIT.md second pass, A2).
_WORD_RE = re.compile(
    r"(?P<break>[,;.!?]|\b(?:but|and|though|however)\b)"
    r"|(?P<negator>\b(?:(?:do|does|did|is|are|ca|could|wo|would)n't|dont|cannot|never|not|no)\b)"
    r"|(?P<negative>\b(?:dislike|hate|less|fewer|without|avoid)\b)"
    r"|(?P<positive>\b(?:like|love|more|enjoy|into)\b)"
)
_ITEM_RE = re.compile(r"\bitem[:\s]?(\d+)")
_RESET_RE = re.compile(r"\breset\b")


def wants_reset(text: str) -> bool:
    return _RESET_RE.search(text.lower()) is not None


def parse_intent(text: str, genres: set[str]) -> list[Mention]:
    """Return every mention that has a sentiment, in the order it was written."""
    text = text.lower().translate(_APOSTROPHES)
    found: list[Mention] = []
    waiting: list[tuple[Kind, str]] = []  # mentions seen before any sentiment
    mood: bool | None = None  # True likes, False dislikes, None unknown
    decided = False  # has this clause had a sentiment word of its own?
    negated = False  # was the last sentiment word a negator with nothing after it?
    used = False  # did this clause's sentiment reach a mention?

    for name, value in _events(text, genres):
        if name == "break":
            found += [Mention(k, v, mood) for k, v in waiting if mood is not None]
            used = used or bool(waiting)
            # "No, ..." on its own says nothing about what follows.
            if mood is False and not used:
                mood = None
            waiting, decided, negated, used = [], False, False, False
        elif name in ("negator", "negative", "positive"):
            if name == "positive" and negated:
                continue
            mood = name == "positive"
            negated = name == "negator"
            decided = True
            found += [Mention(k, v, mood) for k, v in waiting]
            used = used or bool(waiting)
            waiting = []
        else:
            kind: Kind = "genre" if name == "genre" else "item"
            if decided and mood is not None:
                found.append(Mention(kind, value, mood))
                used = True
            else:
                waiting.append((kind, value))
            negated = False
    found += [Mention(k, v, mood) for k, v in waiting if mood is not None]
    return found


def _events(text: str, genres: set[str]) -> list[tuple[str, str]]:
    """Mentions, sentiment words and clause breaks, left to right."""
    events: list[tuple[int, str, str]] = []
    taken: list[tuple[int, int]] = []

    def free(match: re.Match[str]) -> bool:
        return all(match.end() <= start or match.start() >= end for start, end in taken)

    # Longest genre first, so "film noir" is not read as "noir". Mentions claim
    # their span before the word rules run, so "rock and roll" stays in one piece.
    for genre in sorted(genres, key=lambda g: (-len(g), g)):
        for match in re.finditer(rf"(?<!\w){re.escape(genre)}(?!\w)", text):
            if free(match):
                taken.append(match.span())
                events.append((match.start(), "genre", genre))
    for match in _ITEM_RE.finditer(text):
        if free(match):
            taken.append(match.span())
            events.append((match.start(), "item", match.group(1)))
    for match in _WORD_RE.finditer(text):
        if free(match):
            events.append((match.start(), str(match.lastgroup), match.group()))
    return [(name, value) for _, name, value in sorted(events)]
