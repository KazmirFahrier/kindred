"""The grounding gate.

Architectural rule, carried from campaign-copilot: **the model may only surface
items that the recommender put on the whitelist.** A grounded recommender is the
sole source of *what* to recommend; the LLM only controls *how it is phrased*.
Anything the model emits that is not on the whitelist is blocked, not logged and
passed through.

The gate checks three things and rejects the whole response if any of them fails:

* **shape** — valid JSON with real integer ids and non-empty text blurbs;
* **ids** — exactly the whitelist: nothing extra, nothing left out;
* **titles** — a blurb may not name a *different* catalogue item.

What it cannot see: a claim about an item that is false, or a title that is not in
the catalogue at all. Those need a judge (``llm/judge.py``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass


class GroundingError(Exception):
    """Raised when model output is malformed or not grounded in the whitelist."""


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

    Every rejection is a :class:`GroundingError`. This is the trust boundary for
    untrusted output, so no other exception type may escape it.
    """
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError and integers too long to convert;
        # RecursionError covers absurdly nested input.
        raise GroundingError(f"model output is not valid JSON: {type(exc).__name__}") from exc

    if not isinstance(parsed, dict) or "picks" not in parsed:
        raise GroundingError("model output missing 'picks'")
    picks = parsed["picks"]
    if not isinstance(picks, list):
        raise GroundingError("'picks' is not a list")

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
    for explanation in explanations.values():
        _reject_foreign_title(explanation, title_of or {})
    return list(explanations.values())


def _read_pick(pick: object) -> tuple[int, str]:
    if isinstance(pick, dict):
        entity_id, blurb = pick.get("entity_id"), pick.get("blurb")
        # ``type(...) is int`` on purpose: True, 3.9, "3" and Infinity are not ids.
        if type(entity_id) is int and isinstance(blurb, str) and blurb.strip():
            return entity_id, blurb
    raise GroundingError(f"malformed pick: {repr(pick)[:80]}")


def _reject_foreign_title(explanation: Explanation, title_of: Mapping[int, str]) -> None:
    own = title_of.get(explanation.entity_id, "")
    # Remove the item's own title first, so "Alien" inside "Alien 3" is not a hit.
    text = explanation.blurb.replace(own, " ") if own else explanation.blurb
    for title in title_of.values():
        # The cheap substring test keeps this fast on a large catalogue.
        if title and title != own and title in text and _has_whole(title, text):
            raise GroundingError(
                f"blurb for item {explanation.entity_id} names another item: {title[:60]!r}"
            )


def _has_whole(title: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(title)}(?!\w)", text) is not None
