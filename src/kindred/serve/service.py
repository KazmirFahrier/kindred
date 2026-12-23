"""Framework-agnostic recommendation service.

Two production concerns for a recommender live here, independent of any web
framework so they are unit-testable without HTTP:

* **Caching.** The expensive objects (factors, graph, entity maps) are built
  once in :meth:`RecommendationService.build` and reused across requests. A
  recommender that rebuilt its SVD per request could never hit a latency budget.
* **Latency budget.** Every call is timed; the result carries ``latency_ms`` and
  an ``over_budget`` flag so the API can surface — and alerting can gate on —
  requests that breach the budget, rather than failing silently.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from kindred.llm.client import LLMClient
from kindred.llm.context import RecoDeps
from kindred.llm.personalize import ExplainedRecommendation, personalize_from_deps
from kindred.recommend.recommender import Candidate

T = TypeVar("T")

DEFAULT_BUDGET_MS = 150.0


@dataclass(frozen=True)
class Timed(Generic[T]):
    value: T
    latency_ms: float
    over_budget: bool


class RecommendationService:
    def __init__(self, deps: RecoDeps, *, budget_ms: float = DEFAULT_BUDGET_MS) -> None:
        self._deps = deps
        self._budget_ms = budget_ms

    @classmethod
    def build(
        cls, warehouse_path: Path, *, budget_ms: float = DEFAULT_BUDGET_MS
    ) -> RecommendationService:
        return cls(RecoDeps.build(warehouse_path), budget_ms=budget_ms)

    def _timed(self, fn: Callable[[], T]) -> Timed[T]:
        start = time.perf_counter()
        value = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return Timed(
            value=value,
            latency_ms=round(elapsed_ms, 3),
            over_budget=elapsed_ms > self._budget_ms,
        )

    def health(self) -> dict[str, object]:
        return {
            "status": "ok",
            "items": len(self._deps.title_of),
            "budget_ms": self._budget_ms,
        }

    def knows(self, user_id: int) -> bool:
        """False for a user without ratings, who gets the popular items."""
        return self._deps.recommender.knows(user_id)

    def recommend(self, user_id: int, *, k: int = 10) -> Timed[list[Candidate]]:
        return self._timed(lambda: self._deps.recommender.recommend(user_id, k=k))

    def explain(
        self, user_id: int, *, k: int = 6, client: LLMClient | None = None
    ) -> Timed[list[ExplainedRecommendation]]:
        return self._timed(
            lambda: personalize_from_deps(self._deps, user_id, client=client, k=k)
        )
