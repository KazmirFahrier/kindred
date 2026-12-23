"""FastAPI adapter over :class:`RecommendationService`.

The web layer is intentionally thin: it builds the service once at startup
(warming the cache) and translates timed results into JSON. All the real logic
lives in the service, so the API stays a transport concern and remains testable
via ``TestClient`` with no network.

Import of FastAPI is guarded so the rest of the package (and CI's lint/type
steps) does not require the web extra to be installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kindred.config import Settings
from kindred.serve.service import RecommendationService

# The most items one request may ask for. More is refused with a 422.
MAX_K = 100


def create_app(warehouse_path: Path | None = None) -> Any:
    """Construct the FastAPI app with a warmed service cache."""
    from fastapi import FastAPI, Query  # local import keeps the dependency optional

    path = warehouse_path or Settings.from_env().warehouse_path
    service = RecommendationService.build(path)
    app = FastAPI(title="kindred", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, object]:
        return service.health()

    @app.get("/recommend/{user_id}")
    def recommend(user_id: int, k: int = Query(10, ge=1, le=MAX_K)) -> dict[str, object]:
        result = service.recommend(user_id, k=k)
        return {
            "latency_ms": result.latency_ms,
            "over_budget": result.over_budget,
            "known_user": service.knows(user_id),
            "items": [
                {"entity_id": c.entity_id, "domain": c.domain, "score": c.score, "via": c.source}
                for c in result.value
            ],
        }

    @app.get("/explain/{user_id}")
    def explain(user_id: int, k: int = Query(6, ge=1, le=MAX_K)) -> dict[str, object]:
        result = service.explain(user_id, k=k)
        return {
            "latency_ms": result.latency_ms,
            "over_budget": result.over_budget,
            "known_user": service.knows(user_id),
            "text_fallback": any(r.fallback for r in result.value),
            "items": [
                {
                    "entity_id": r.entity_id,
                    "domain": r.domain,
                    "title": r.title,
                    "reason": r.reason,
                    "blurb": r.blurb,
                }
                for r in result.value
            ],
        }

    return app
