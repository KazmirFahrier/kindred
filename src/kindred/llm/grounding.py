"""The grounding gate.

Architectural rule, carried from campaign-copilot: **the model may only surface
items that the recommender put on the whitelist.** A grounded recommender is the
sole source of *what* to recommend; the LLM only controls *how it is phrased*.
Anything the model emits that is not on the whitelist is blocked, not logged and
passed through.

The gate checks three things and rejects the whole response if any of them fails:

* **shape** — valid JSON with real integer ids and non-empty text blurbs;
* **ids** — exactly the whitelist: nothing extra, nothing left out;
* **text** — a blurb is short and does not name a *different* catalogue item.

What it cannot see: a claim about an item that is false, or a title that is not in
the catalogue at all. Those need a judge (``llm/judge.py``). And it can refuse a good
sentence when a title is an ordinary word: with a film called "It" in the catalogue,
"It is a dark one" about another item is refused.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass


class GroundingError(Exception):
    """Raised when model output is malformed or not grounded in the whitelist."""


# The longest blurb accepted from a model. The prompt states the same number.
MAX_BLURB_CHARS = 300


@dataclass(frozen=True)
class Explanation:
    entity_id: int
    blurb: str


def parse_and_gate(
    raw: str, allowed_ids: set[int], *, title_of: Mapping[int, str] | None = None
) -> list[Explanation]:
    """Parse the model's JSON and reject anything ungrounded.

    Contract for ``raw``: ``{"picks": [{"entity_id": int, "blurb": str}, ...]}``,
    one pick per id in ``allowed_ids``. The whole response is rejected on any
    violation — we do not silently keep the valid subset, because a model that
    invents one item has demonstrated it cannot be trusted for this turn.

    The text checks run only when ``title_of`` is given. They are for text a model
    wrote; the template copies its text from the evidence.

    Every rejection is a :class:`GroundingError`. This is the trust boundary for
    untrusted output, so no other exception type may escape it.
    """
    picks = read_list(raw, "picks", GroundingError)

    explanations: dict[int, Explanation] = {}
    ungrounded: list[int] = []
    for pick in picks:
        entity_id, blurb = _read_pick(pick)
        if entity_id not in allowed_ids:
            ungrounded.append(entity_id)
            continue
        # Keep the first: a model repeating an id must not double-surface it.
        explanations.setdefault(entity_id, Explanation(entity_id=entity_id, blurb=blurb))

    if ungrounded:
        raise GroundingError(
            f"model recommended {len(ungrounded)} item(s) not on the whitelist: "
            f"{str(ungrounded)[:80]}"
        )
    missing = allowed_ids - set(explanations)
    if missing:
        raise GroundingError(f"model left out {len(missing)} whitelisted item(s)")
    if title_of is not None:
        lowered = {title: title.lower() for title in title_of.values() if title}
        for explanation in explanations.values():
            _check_text(explanation, title_of.get(explanation.entity_id, ""), lowered)
    return list(explanations.values())


def read_list(raw: str, key: str, error: type[Exception]) -> list[object]:
    """Return the list under ``key`` in a model's JSON answer, or raise ``error``.

    Shared by the gate and the judge: both read answers that nobody controls.
    """
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError and integers too long to convert;
        # RecursionError covers absurdly nested input.
        raise error(f"model output is not valid JSON: {type(exc).__name__}") from exc
    if not isinstance(parsed, dict) or key not in parsed:
        raise error(f"model output missing '{key}'")
    items = parsed[key]
    if not isinstance(items, list):
        raise error(f"'{key}' is not a list")
    return items


def _read_pick(pick: object) -> tuple[int, str]:
    if isinstance(pick, dict):
        entity_id, blurb = pick.get("entity_id"), pick.get("blurb")
        # ``type(...) is int`` on purpose: True, 3.9, "3" and Infinity are not ids.
        if type(entity_id) is int and isinstance(blurb, str) and blurb.strip():
            return entity_id, blurb
    raise GroundingError(f"malformed pick: {repr(pick)[:80]}")


def _check_text(explanation: Explanation, own: str, lowered: Mapping[str, str]) -> None:
    """Refuse a blurb that is too long or that names another catalogue item."""
    text = explanation.blurb
    if len(text) > MAX_BLURB_CHARS:
        raise GroundingError(
            f"blurb for item {explanation.entity_id} is longer than {MAX_BLURB_CHARS} characters"
        )
    # The cheap substring test keeps this fast on a large catalogue.
    text_lowered = text.lower()
    named = [title for title, low in lowered.items() if low in text_lowered]
    # Longest title first, and blank out each one found, so "Alien 3" is never read
    # as "Alien", whichever of the two the blurb is about.
    for title in sorted(named, key=len, reverse=True):
        # A one-word title is often an ordinary word, so it counts only when it is
        # written as in the catalogue: "Heat" is a film, "heat" may not be.
        flags = 0 if title.isalpha() else re.IGNORECASE
        text, hits = re.subn(rf"(?<!\w){re.escape(title)}(?!\w)", "\0", text, flags=flags)
        if hits and title != own:
            raise GroundingError(
                f"blurb for item {explanation.entity_id} names another item: {title[:60]!r}"
            )
