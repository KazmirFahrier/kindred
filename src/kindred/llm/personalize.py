"""Personalization orchestrator: retrieve -> prompt -> gate.

Flow:
1. Build the grounded context (recommender whitelist + graph evidence).
2. Prompt the LLM with the evidence only, asking it to phrase each pick.
3. Run the output through the grounding gate so nothing off-whitelist survives.

The LLM never sees the full catalogue — only the evidence — so even a
non-compliant model is bounded by what the gate will accept.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from kindred.llm.client import LLMClient, TemplateClient
from kindred.llm.context import (
    GroundedContext,
    RecoDeps,
    build_context,
    build_context_from_deps,
)
from kindred.llm.grounding import Explanation, parse_and_gate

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
    return (
        f"User {ctx.user_id} wants recommendations across domains.\n"
        "Phrase one short blurb per candidate. Do not add items.\n"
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
    llm = client if client is not None else TemplateClient()

    raw = llm.complete(_SYSTEM, _build_user_prompt(ctx))
    explanations: list[Explanation] = parse_and_gate(raw, ctx.allowed_ids)

    by_id = {e.entity_id: e for e in ctx.evidence}
    out: list[ExplainedRecommendation] = []
    for exp in explanations:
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
