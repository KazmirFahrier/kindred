"""Provider-agnostic LLM interface.

One :class:`LLMClient` protocol; real providers (OpenAI, Anthropic, a local
Hugging Face model) are thin adapters behind it. Nothing in the personalization
layer imports a provider SDK directly, so the layer is testable offline and the
provider is a deploy-time choice.

Two deterministic clients ship for testing and offline runs:

* :class:`ScriptedClient` — returns pre-set replies in order; the deterministic
  seam the eval/tests use, mirroring the ``ScriptedClient`` pattern from
  campaign-copilot.
* :class:`TemplateClient` — a rule-based "LLM" that phrases explanations from the
  grounded evidence it is given. It cannot invent items because it only ever
  emits ids from the candidate payload, which lets the whole pipeline run with
  no API key while still exercising the grounding gate.
"""

from __future__ import annotations

import json
from typing import Protocol


class LLMClientError(Exception):
    """Raised by an adapter when the provider call itself fails (timeout, 5xx)."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str:
        """Return the model's completion for a system+user prompt.

        Adapters raise :class:`LLMClientError` when the provider fails, so the
        caller can retry and then fall back.
        """
        ...


class ScriptedClient:
    """Replays canned responses in order. Raises if over-drawn."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._i = 0

    def complete(self, system: str, user: str) -> str:
        if self._i >= len(self._responses):
            raise RuntimeError("ScriptedClient exhausted")
        reply = self._responses[self._i]
        self._i += 1
        return reply


class TemplateClient:
    """Deterministic, rule-based stand-in for a real LLM.

    Expects the user prompt to contain a JSON block under the marker
    ``CANDIDATES_JSON:`` — a list of ``{entity_id, title, domain, reason}``. It
    emits a JSON object ``{"picks": [{entity_id, blurb}, ...]}`` phrasing each
    reason as a sentence. Because it copies ids straight from the input, it is
    structurally incapable of hallucinating an item.
    """

    _MARKER = "CANDIDATES_JSON:"

    def complete(self, system: str, user: str) -> str:
        payload = user.split(self._MARKER, 1)[1].strip() if self._MARKER in user else "[]"
        candidates = json.loads(payload)
        picks = [
            {
                "entity_id": int(c["entity_id"]),
                "blurb": (
                    f"Because you liked similar work, and this {c['domain']} title "
                    f"{c['reason']}, '{c['title']}' should land well."
                ),
            }
            for c in candidates
        ]
        return json.dumps({"picks": picks})
