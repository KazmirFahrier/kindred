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

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import TypeVar

import networkx as nx

from kindred.graph.build import build_taste_graph
from kindred.graph.related import related_items
from kindred.llm.client import LLMClient
from kindred.llm.context import Evidence, GroundedContext
from kindred.llm.intent import parse_intent, wants_reset
from kindred.llm.memory import ConversationMemory
from kindred.llm.personalize import ExplainedRecommendation, phrase
from kindred.recommend.recommender import RELATED_PER_SEED, Recommender
from kindred.warehouse_io import read_entities

T = TypeVar("T")

log = logging.getLogger(__name__)


@dataclass
class TasteProfile:
    liked_items: set[int] = field(default_factory=set)
    disliked_items: set[int] = field(default_factory=set)
    boosted_genres: list[str] = field(default_factory=list)  # latest request last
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
        self._client = client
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

    def _parse(self, turn: str) -> list[str]:
        """Update the profile. Returns the item ids that are not in the catalogue."""
        unknown: list[str] = []
        if wants_reset(turn):
            self.profile.reset()
            self.memory.pinned.clear()
            return unknown
        known_items = {str(i): i for i in self._genre_of}
        for mention in parse_intent(turn, self._known_genres):
            if mention.kind == "genre":
                self._set_genre(mention.value, liked=mention.liked)
            elif mention.value in known_items:
                self._set_item(known_items[mention.value], liked=mention.liked)
            else:
                unknown.append(mention.value)
        return unknown

    def _set_genre(self, genre: str, *, liked: bool) -> None:
        boosted, muted = self.profile.boosted_genres, self.profile.muted_genres
        if genre in boosted:
            boosted.remove(genre)
        muted.discard(genre)
        pin, unpin = f"boost:{genre}", f"mute:{genre}"
        if liked:
            boosted.append(genre)
        else:
            muted.add(genre)
            pin, unpin = unpin, pin
        self.memory.pin(pin, "true")
        self.memory.unpin(unpin)  # a changed mind replaces the old fact

    def _set_item(self, item: int, *, liked: bool) -> None:
        add, remove = self.profile.liked_items, self.profile.disliked_items
        pin, unpin = f"like:item:{item}", f"dislike:item:{item}"
        if not liked:
            add, remove, pin, unpin = remove, add, unpin, pin
        add.add(item)
        remove.discard(item)
        self.memory.pin(pin, "true")
        self.memory.unpin(unpin)

    # ---- tool orchestration ----------------------------------------------

    def _with_recovery(self, name: str, fn: Callable[[], T], fallback: T) -> tuple[T, bool]:
        """Run a tool with exactly one retry, then degrade to ``fallback``."""
        # Catches every exception, not only ToolError: a real failure (a locked
        # file, a bad index) must degrade the turn too. Each one is logged with its
        # traceback, so nothing is hidden.
        for attempt in (1, 2):
            try:
                return fn(), False
            except Exception:
                log.exception("tool %r failed (attempt %d of 2)", name, attempt)
        return fallback, True

    def _candidate_ids(self) -> list[int]:
        if self._fail_next_tool > 0:
            self._fail_next_tool -= 1
            raise ToolError("candidate tool failed")
        seeds = sorted(self.profile.liked_items)
        # No user identity here — a chat user is defined only by stated prefs.
        # With no seeds this yields a neutral popularity baseline, never another
        # user's personalized taste (see AUDIT.md H1).
        # Rank the whole catalogue: a boost or a mute can only act on candidates it
        # can see, and the 25 most popular items cover four genres out of eleven.
        base = self._rec.recommend_cold_start(seeds, k=self._rec.catalogue_size)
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
        return self._take_turns([i for _, i in scored])

    def _take_turns(self, ranked: list[int]) -> list[int]:
        """Let the boosted genres take turns in their places, latest request first.

        Every boost adds the same amount, so popularity decided between two boosted
        genres: "more ambient" and then "more noir" gave five ambient picks. Items
        outside the boosted genres keep their places.
        """
        queues = [
            [i for i in ranked if self._genre_of.get(i) == genre]
            for genre in reversed(self.profile.boosted_genres)
        ]
        turns = iter([i for row in zip_longest(*queues) for i in row if i is not None])
        boosted = {i for queue in queues for i in queue}
        return [next(turns) if i in boosted else i for i in ranked]

    def _reason_for(self, entity_id: int, graph_reasons: dict[int, str]) -> str:
        genre = self._genre_of.get(entity_id, "")
        if genre in self.profile.boosted_genres:
            return f"you asked for more {genre}"
        if entity_id in graph_reasons:
            return graph_reasons[entity_id]
        return "is popular with other users"

    def _graph_reasons(self) -> dict[int, str]:
        reasons: dict[int, str] = {}
        for seed in sorted(self.profile.liked_items):
            try:
                for rel in related_items(self._graph, seed, limit=RELATED_PER_SEED):
                    reasons.setdefault(rel.entity_id, rel.reason)
            except KeyError:
                continue
        return reasons

    # ---- public turn loop -------------------------------------------------

    def handle(self, turn: str, *, k: int = 5) -> AgentReply:
        self.memory.add_turn("user", turn)
        unknown = self._parse(turn)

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
        ctx = GroundedContext(
            user_id=-1,
            evidence=evidence,
            title_of=self._title_of,
            preferences=self.memory.preferences(),
        )

        recs: list[ExplainedRecommendation] = []
        if evidence:
            phrased = phrase(ctx, self._client)
            by_id = {e.entity_id: e for e in evidence}
            recs = [
                ExplainedRecommendation(
                    entity_id=x.entity_id,
                    title=by_id[x.entity_id].title,
                    domain=by_id[x.entity_id].domain,
                    reason=by_id[x.entity_id].reason,
                    blurb=x.blurb,
                    fallback=phrased.fallback,
                )
                for x in phrased.explanations
            ]

        message = self._summarize(len(recs), degraded)
        if unknown:
            message += f" I do not know item {', '.join(u[:20] for u in unknown[:3])}."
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
        if n == 0:
            return f"Nothing left fits{pref_str}. Bring a genre back, or say 'reset'."
        return f"Here {'is 1 pick' if n == 1 else f'are {n} picks'} tuned to your taste{pref_str}."
