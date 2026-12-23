"""Read likes and dislikes out of one chat message.

Rules, not a model. The unit is a *mention* (a known genre or ``item:<id>``) and
the sentiment that governs it, so one message can hold opposite wishes: "more
noir but less comedy" boosts one and mutes the other.

How sentiment is assigned:

* a mention takes the nearest sentiment word before it in its clause, or the
  first one after it ("noir is not for me");
* a negator turns a positive word around ("don't like", "no more") and cancels a
  negative one ("don't hate" is not a wish);
* a mention that directly follows a clause break continues the clause before it
  ("I like noir and jazz", "I hate noir, folk and comedy"). Any other word in
  between ends that: "I hate noir, play jazz" says nothing certain about jazz.

Where the rules cannot tell, they should do nothing: a missed wish is easier to
forgive than the opposite of what the user asked. Anything subtler than this is a
job for a model with a fixed output schema.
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
# The first three groups are phrases that mean something other than their words.
# "Not only X" is a wish for X when a "but" follows, and unclear when none does.
_WORD_RE = re.compile(
    r"(?P<like_phrase>\bnot (?:only|just)\b(?=[^;.!?]{0,80}\bbut\b)"
    r"|\b(?:can't|cannot|couldn't) get enough\b)"
    r"|(?P<dislike_phrase>\banything but\b|\b(?:tired|sick) of\b)"
    r"|(?P<neutral>\bnot (?:only|just)\b|\b(?:not|isn't|aren't) bad\b"
    r"|\bused to (?:like|love|enjoy|hate|dislike|avoid)\b"
    r"|\b(?:don't|wouldn't|do not|would not|never) mind\b|\bthan\b)"
    r"|(?P<break>[,;.!?]|\b(?:but|and|though|however)\b)"
    r"|(?P<negator>\b(?:(?:do|does|did|is|are|ca|could|wo|would)n't|dont|cannot|never|not|no)\b)"
    r"|(?P<negative>\b(?:dislike|hate|less|fewer|without|avoid)\b)"
    r"|(?P<positive>\b(?:like|love|more|enjoy|into|want|show|give)\b)"
    r"|(?P<glue>\b(?:also|or|some|any|the|even|maybe)\b)"
    r"|(?P<other>\w+)"
)
_CLAUSE_END_RE = re.compile(r"[,;.!?]|\b(?:but|and|so)\b")
_TOKEN_RE = re.compile(r"[\w']+")


def _normalize(text: str) -> str:
    return " ".join(text.lower().translate(_APOSTROPHES).split())


def wants_reset(text: str) -> bool:
    """True for "reset", false for "do not reset" and for "preset"."""
    for clause in _CLAUSE_END_RE.split(_normalize(text)):
        words = _TOKEN_RE.findall(clause)
        if "reset" in words:
            before = words[: words.index("reset")]
            if not any(w in ("not", "never", "dont") or w.endswith("n't") for w in before):
                return True
    return False


def parse_intent(text: str, genres: set[str]) -> list[Mention]:
    """Return every mention that has a sentiment, in the order it was written."""
    text = _normalize(text)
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
        elif name == "neutral" or (name == "negative" and negated):
            # "used to like", "than", "don't hate": known words, but not a wish.
            mood, decided, negated, waiting = None, True, False, []
        elif name == "other":
            if not decided:
                mood = None  # a new thought, so the last clause's sentiment ends
        elif name in ("negator", "negative", "dislike_phrase", "positive", "like_phrase"):
            decided = True
            if name == "negator":
                mood, negated = False, True
                continue  # "noir I don't ...": the next word decides what this means
            if name == "positive" and negated:
                mood = False  # and stay negated: "don't like or love"
            else:
                mood, negated = name in ("positive", "like_phrase"), False
            found += [Mention(k, v, mood) for k, v in waiting]
            used = used or bool(waiting)
            waiting = []
        else:
            kind: Kind = "genre" if name == "genre" else "item"
            if negated:
                waiting = []  # "noir not comedy" says something about comedy only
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

    def claim(pattern: str, name: str, source: str) -> str:
        """Record every match, then blank it out so later patterns cannot see it."""

        def blank(match: re.Match[str]) -> str:
            events.append((match.start(), name, match.group(1)))
            return "\0" * len(match.group())

        return re.sub(pattern, blank, source)

    # Mentions go before the word rules, so "rock and roll" stays in one piece.
    # Longest genre first, so "film noir" is not read as "noir".
    if genres:
        names = "|".join(re.escape(g) for g in sorted(genres, key=lambda g: (-len(g), g)))
        text = claim(rf"(?<!\w)({names})(?!\w)", "genre", text)
    text = claim(r"\bitem[:\s]?(\d+)", "item", text)
    for match in _WORD_RE.finditer(text):
        if match.lastgroup != "glue":
            events.append((match.start(), str(match.lastgroup), match.group()))
    return [(name, value) for _, name, value in sorted(events)]
