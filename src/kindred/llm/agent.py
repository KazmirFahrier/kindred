"""Conversational taste agent.

Multi-turn refinement: the user says what they like and dislike ("more noir",
"not item:5"), the agent updates a durable :class:`TasteProfile`, re-runs the
grounded recommender, and phrases the result through the same grounding gate as
Phase 4. Every stated preference is pinned in :class:`ConversationMemory`, so it
survives compression across a long chat.

Tool orchestration follows the campaign-copilot discipline of **one recovery
attempt per tool**: a failing tool call is retried exactly once, then the agent
degrades gracefully rather than crashing the turn or retrying forever.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import networkx as nx

from kindred.graph.build import build_taste_graph
from kindred.graph.related import related_items
from kindred.llm.client import LLMClient, TemplateClient
from kindred.llm.context import Evidence, GroundedContext
from kindred.llm.grounding import parse_and_gate
from kindred.llm.memory import ConversationMemory
from kindred.llm.personalize import _SYSTEM, ExplainedRecommendation, _build_user_prompt
from kindred.recommend.recommender import Recommender
from kindred.warehouse_io import read_entities

T = TypeVar("T")

_ITEM_RE = re.compile(r"item[:\s]?(\d+)")
# Word-boundary matching, not naive substring: otherwise "piano" contains "no",
# "regardless" contains "less", "unless" contains "less" — all mis-parsed as
# negative sentiment (see AUDIT.md second pass, A2).
_NEG_RE = re.compile(r"\b(?:don't like|dont like|dislike|hate|less|not|no|without)\b")
_POS_RE = re.compile(r"\b(?:like|love|more|enjoy|into)\b")


@dataclass
class TasteProfile:
    liked_items: set[int] = field(default_factory=set)
    disliked_items: set[int] = field(default_factory=set)
    boosted_genres: set[str] = field(default_factory=set)
    muted_genres: set[str] = field(default_factory=set)

    def reset(self) -> None:
        self.liked_items.clear()
        self.disliked_items.clear()
        self.boosted_genres.clear()
        self.muted_genres.clear()


@dataclass
class AgentReply:
    message: str
    recommendations: list[ExplainedRecommendation]
    degraded: bool = False


class ToolError(Exception):
    """Raised inside a tool to exercise the recovery path."""


class TasteAgent:
    def __init__(
        self,
        recommender: Recommender,
        graph: nx.Graph,
        *,
        genre_of: dict[int, str],
        domain_of: dict[int, str],
        title_of: dict[int, str],
        client: LLMClient | None = None,
    ) -> None:
        self._rec = recommender
        self._graph = graph
        self._genre_of = genre_of
        self._domain_of = domain_of
        self._title_of = title_of
        self._client = client if client is not None else TemplateClient()
        self._known_genres = set(genre_of.values())
        self.profile = TasteProfile()
        self.memory = ConversationMemory()
        # Optional fault injection for exercising one-recovery-attempt.
        self._fail_next_tool = 0

    @classmethod
    def build(cls, warehouse_path: Path, *, client: LLMClient | None = None) -> TasteAgent:
        entities = read_entities(warehouse_path)
        genre_of = {
            int(e): str(g) for e, g in zip(entities["entity_id"], entities["genre"], strict=True)
        }
        domain_of = {
            int(e): str(d) for e, d in zip(entities["entity_id"], entities["domain"], strict=True)
        }
        title_of = {
            int(e): str(t) for e, t in zip(entities["entity_id"], entities["title"], strict=True)
        }
        return cls(
            Recommender.build(warehouse_path),
            build_taste_graph(warehouse_path),
            genre_of=genre_of,
            domain_of=domain_of,
            title_of=title_of,
            client=client,
        )

    # ---- intent parsing ---------------------------------------------------

    def _parse(self, turn: str) -> None:
        text = turn.lower().strip()
        if "reset" in text:
            self.profile.reset()
            self.memory.pinned.clear()
            return

        items = {int(m) for m in _ITEM_RE.findall(text)}
        genres = {g for g in self._known_genres if re.search(rf"\b{re.escape(g)}\b", text)}
        negative = bool(_NEG_RE.search(text))
        positive = (not negative) and bool(_POS_RE.search(text))

        if negative:
            for i in items:
                self.profile.disliked_items.add(i)
                self.profile.liked_items.discard(i)
                self.memory.pin(f"dislike:item:{i}", "true")
            for g in genres:
                self.profile.muted_genres.add(g)
                self.profile.boosted_genres.discard(g)
                self.memory.pin(f"mute:{g}", "true")
        elif positive:
            for i in items:
                self.profile.liked_items.add(i)
                self.profile.disliked_items.discard(i)
                self.memory.pin(f"like:item:{i}", "true")
            for g in genres:
                self.profile.boosted_genres.add(g)
                self.profile.muted_genres.discard(g)
                self.memory.pin(f"boost:{g}", "true")

    # ---- tool orchestration ----------------------------------------------

    def _with_recovery(self, name: str, fn: Callable[[], T], fallback: T) -> tuple[T, bool]:
        """Run a tool with exactly one retry, then degrade to ``fallback``."""
        try:
            return fn(), False
        except ToolError:
            try:
                return fn(), False  # single recovery attempt
            except ToolError:
                return fallback, True

    def _candidate_ids(self) -> list[int]:
        if self._fail_next_tool > 0:
            self._fail_next_tool -= 1
            raise ToolError("candidate tool failed")
        seeds = sorted(self.profile.liked_items)
        # No user identity here — a chat user is defined only by stated prefs.
        # With no seeds this yields a neutral popularity baseline, never another
        # user's personalized taste (see AUDIT.md H1).
        base = self._rec.recommend_cold_start(seeds, k=25)
        scored: list[tuple[float, int]] = []
        for cand in base:
            if cand.entity_id in self.profile.disliked_items:
                continue
            genre = self._genre_of.get(cand.entity_id, "")
            if genre in self.profile.muted_genres:
                continue
            boost = 0.5 if genre in self.profile.boosted_genres else 0.0
            scored.append((cand.score + boost, cand.entity_id))
        scored.sort(key=lambda kv: (-kv[0], kv[1]))
        return [i for _, i in scored]

    def _reason_for(self, entity_id: int, graph_reasons: dict[int, str]) -> str:
        genre = self._genre_of.get(entity_id, "")
        if genre in self.profile.boosted_genres:
            return f"you asked for more {genre}"
        if entity_id in graph_reasons:
            return graph_reasons[entity_id]
        return "matches your evolving taste profile"

    def _graph_reasons(self) -> dict[int, str]:
        reasons: dict[int, str] = {}
        for seed in sorted(self.profile.liked_items):
            try:
                for rel in related_items(self._graph, seed, limit=15):
                    reasons.setdefault(rel.entity_id, rel.reason)
            except KeyError:
                continue
        return reasons

    # ---- public turn loop -------------------------------------------------

    def handle(self, turn: str, *, k: int = 5) -> AgentReply:
        self.memory.add_turn("user", turn)
        self._parse(turn)

        empty: list[int] = []
        ids, degraded = self._with_recovery("candidates", self._candidate_ids, fallback=empty)
        graph_reasons = self._graph_reasons()

        evidence = [
            Evidence(
                entity_id=i,
                title=self._title_of.get(i, f"item-{i}"),
                domain=self._domain_of.get(i, ""),
                reason=self._reason_for(i, graph_reasons),
            )
            for i in ids[:k]
        ]
        ctx = GroundedContext(user_id=-1, evidence=evidence)

        recs: list[ExplainedRecommendation] = []
        if evidence:
            raw = self._client.complete(_SYSTEM, _build_user_prompt(ctx))
            explanations = parse_and_gate(raw, ctx.allowed_ids)
            by_id = {e.entity_id: e for e in evidence}
            recs = [
                ExplainedRecommendation(
                    entity_id=x.entity_id,
                    title=by_id[x.entity_id].title,
                    domain=by_id[x.entity_id].domain,
                    reason=by_id[x.entity_id].reason,
                    blurb=x.blurb,
                )
                for x in explanations
            ]

        message = self._summarize(len(recs), degraded)
        self.memory.add_turn("agent", message)
        return AgentReply(message=message, recommendations=recs, degraded=degraded)

    def _summarize(self, n: int, degraded: bool) -> str:
        if degraded:
            return "I hit a snag fetching candidates and recovered with a reduced set."
        prefs: list[str] = []
        if self.profile.boosted_genres:
            prefs.append(f"more {', '.join(sorted(self.profile.boosted_genres))}")
        if self.profile.muted_genres:
            prefs.append(f"less {', '.join(sorted(self.profile.muted_genres))}")
        pref_str = f" ({'; '.join(prefs)})" if prefs else ""
        return f"Here are {n} picks tuned to your taste{pref_str}."
