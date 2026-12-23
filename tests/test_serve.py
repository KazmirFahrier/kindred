"""Serving layer: cached service, latency budget, FastAPI endpoints."""

from __future__ import annotations

from kindred.config import Settings
from kindred.serve.app import create_app
from kindred.serve.service import RecommendationService


def test_service_recommend_is_timed(settings: Settings, pipeline_result: object) -> None:
    service = RecommendationService.build(settings.warehouse_path)
    result = service.recommend(0, k=10)
    assert len(result.value) == 10
    assert result.latency_ms >= 0.0
    assert isinstance(result.over_budget, bool)


def test_cached_request_is_far_cheaper_than_build(
    settings: Settings, pipeline_result: object
) -> None:
    # Verify caching actually pays off: a per-request call must be an order of
    # magnitude cheaper than a full build (which pays the SVD/graph cost). A
    # regression that rebuilt deps per request would fail this. (AUDIT.md M3)
    import time

    start = time.perf_counter()
    service = RecommendationService.build(settings.warehouse_path)
    build_ms = (time.perf_counter() - start) * 1000.0

    request_ms = service.recommend(0, k=10).latency_ms
    assert request_ms * 10 < build_ms, (
        f"request {request_ms:.3f}ms not <<  build {build_ms:.3f}ms — caching broken?"
    )


def test_over_budget_flag_trips_on_tiny_budget(
    settings: Settings, pipeline_result: object
) -> None:
    strict = RecommendationService.build(settings.warehouse_path, budget_ms=0.0)
    assert strict.recommend(0, k=10).over_budget is True


def test_fastapi_endpoints(settings: Settings, pipeline_result: object) -> None:
    from fastapi.testclient import TestClient

    app = create_app(settings.warehouse_path)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    rec = client.get("/recommend/0", params={"k": 5})
    assert rec.status_code == 200
    body = rec.json()
    assert len(body["items"]) == 5
    assert "latency_ms" in body
    assert body["known_user"] is True
    assert client.get("/recommend/9999999").json()["known_user"] is False

    # k is capped: a request for the whole catalogue is refused, not served.
    for bad in (0, 101):
        assert client.get("/recommend/0", params={"k": bad}).status_code == 422

    exp = client.get("/explain/0", params={"k": 4})
    assert exp.status_code == 200
    assert all("blurb" in item for item in exp.json()["items"])
    assert exp.json()["text_fallback"] is False
