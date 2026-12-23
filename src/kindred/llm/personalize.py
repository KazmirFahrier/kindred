"""Personalization orchestrator: retrieve -> prompt -> gate.

Flow:
1. Build the grounded context (recommender whitelist + graph evidence).
2. Prompt the LLM with the evidence only, asking it to phrase each pick.
3. Run the output through the grounding gate so nothing off-whitelist survives.
4. If the gate rejects it, ask once more, then fall back to the template, so the
   user always gets the recommender's list and never an error page.

The LLM never sees the full catalogue — only the evidence — so even a
non-compliant model is bounded by what the gate will accept.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from kindred.llm.client import LLMClient, LLMClientError, TemplateClient
from kindred.llm.context import (
    GroundedContext,
    RecoDeps,
    build_context,
    build_context_from_deps,
)
from kindred.llm.grounding import Explanation, GroundingError, parse_and_gate

log = logging.getLogger(__name__)

_SYSTEM = (
    "You are a cross-domain taste concierge. You recommend films, music and "
    "books. You may ONLY recommend items present in the provided candidate list, "
    "and you must ground each recommendation in the reason supplied for it. "
    "Return JSON: {\"picks\": [{\"entity_id\": int, \"blurb\": str}]}."
)


@dataclass(frozen=True)
class ExplainedRecommendation:
    entity_id: int
    title: str
    domain: str
    reason: str
    blurb: str


def _build_user_prompt(ctx: GroundedContext) -> str:
    candidates = [
        {"entity_id": e.entity_id, "title": e.title, "domain": e.domain, "reason": e.reason}
        for e in ctx.evidence
    ]
    wants = f"The user asked for: {'; '.join(ctx.preferences)}.\n" if ctx.preferences else ""
    return (
        f"User {ctx.user_id} wants recommendations across domains.\n"
        f"{wants}"
        "Phrase one short blurb per candidate. Do not add or leave out items.\n"
        f"CANDIDATES_JSON: {json.dumps(candidates)}"
    )


def personalize(
    warehouse_path: Path,
    user_id: int,
    *,
    client: LLMClient | None = None,
    k: int = 8,
) -> list[ExplainedRecommendation]:
    """Return grounded, LLM-phrased recommendations for a user."""
    return _personalize_ctx(build_context(warehouse_path, user_id, k=k), client)


def personalize_from_deps(
    deps: RecoDeps,
    user_id: int,
    *,
    client: LLMClient | None = None,
    k: int = 8,
) -> list[ExplainedRecommendation]:
    """Cached-deps path used by the serving layer to stay within budget."""
    return _personalize_ctx(build_context_from_deps(deps, user_id, k=k), client)


def _personalize_ctx(
    ctx: GroundedContext, client: LLMClient | None
) -> list[ExplainedRecommendation]:
    by_id = {e.entity_id: e for e in ctx.evidence}
    out: list[ExplainedRecommendation] = []
    for exp in phrase(ctx, client):
        ev = by_id[exp.entity_id]
        out.append(
            ExplainedRecommendation(
                entity_id=ev.entity_id,
                title=ev.title,
                domain=ev.domain,
                reason=ev.reason,
                blurb=exp.blurb,
            )
        )
    return out


def phrase(ctx: GroundedContext, client: LLMClient | None) -> list[Explanation]:
    """Get one gated blurb per candidate: try, retry once, then use the template."""
    prompt = _build_user_prompt(ctx)
    if client is not None:
        for attempt in (1, 2):
            try:
                raw = client.complete(_SYSTEM, prompt)
                return parse_and_gate(raw, ctx.allowed_ids, title_of=ctx.title_of)
            except (GroundingError, LLMClientError) as exc:
                log.warning(
                    "attempt %d with %s rejected: %s", attempt, type(client).__name__, exc
                )
    # The template copies ids and reasons from the evidence, so the only check it
    # needs is the id gate. The title check is for text a model wrote.
    return parse_and_gate(TemplateClient().complete(_SYSTEM, prompt), ctx.allowed_ids)
