"""The grounding gate.

Architectural rule, carried from campaign-copilot: **the model may only surface
items that the recommender put on the whitelist.** A grounded recommender is the
sole source of *what* to recommend; the LLM only controls *how it is phrased*.
Anything the model emits that is not on the whitelist is blocked, not logged and
passed through — a hallucinated recommendation is a correctness failure, so it
fails loudly.

The gate also rejects malformed model output (bad JSON, wrong shape) rather than
silently returning nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


class GroundingError(Exception):
    """Raised when model output references items outside the whitelist."""


@dataclass(frozen=True)
class Explanation:
    entity_id: int
    blurb: str


def parse_and_gate(raw: str, allowed_ids: set[int]) -> list[Explanation]:
    """Parse the model's JSON and reject anything ungrounded.

    Contract for ``raw``: ``{"picks": [{"entity_id": int, "blurb": str}, ...]}``.
    Every ``entity_id`` MUST be in ``allowed_ids`` or the whole response is
    rejected — we do not silently keep the valid subset, because a model that
    invents one item has demonstrated it cannot be trusted for this turn.
    """
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GroundingError(f"model output is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict) or "picks" not in parsed:
        raise GroundingError("model output missing 'picks'")
    picks = parsed["picks"]
    if not isinstance(picks, list):
        raise GroundingError("'picks' is not a list")

    explanations: list[Explanation] = []
    ungrounded: list[int] = []
    seen: set[int] = set()
    for pick in picks:
        if not isinstance(pick, dict) or "entity_id" not in pick or "blurb" not in pick:
            raise GroundingError(f"malformed pick: {pick!r}")
        # The gate is the trust boundary for untrusted model output: a bad
        # entity_id must surface as a GroundingError, never a raw ValueError /
        # TypeError that callers catching GroundingError would miss.
        try:
            entity_id = int(pick["entity_id"])
        except (TypeError, ValueError) as exc:
            raise GroundingError(f"non-integer entity_id: {pick['entity_id']!r}") from exc
        if entity_id not in allowed_ids:
            ungrounded.append(entity_id)
            continue
        if entity_id in seen:
            continue  # dedup: a model repeating an id must not double-surface it
        seen.add(entity_id)
        explanations.append(Explanation(entity_id=entity_id, blurb=str(pick["blurb"])))

    if ungrounded:
        raise GroundingError(
            f"model recommended {len(ungrounded)} item(s) not on the whitelist: {ungrounded}"
        )
    return explanations
