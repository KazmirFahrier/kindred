"""Matrix factorization sanity + determinism."""

from __future__ import annotations

import numpy as np

from kindred.config import Settings
from kindred.embeddings.factorize import factorize


def test_factors_shapes_and_determinism(settings: Settings, pipeline_result: object) -> None:
    a = factorize(settings.warehouse_path, dim=8)
    b = factorize(settings.warehouse_path, dim=8)
    assert a.user_factors.shape == (len(a.user_ids), 8)
    assert a.item_factors.shape == (len(a.item_ids), 8)
    assert np.allclose(a.item_factors, b.item_factors)


def test_predict_all_matches_predict(settings: Settings, pipeline_result: object) -> None:
    f = factorize(settings.warehouse_path)
    for user in f.user_ids[:5]:
        assert np.allclose(f.predict_all(user), [f.predict(user, i) for i in f.item_ids])


def test_predictions_are_finite_and_reasonable(
    settings: Settings, pipeline_result: object
) -> None:
    f = factorize(settings.warehouse_path, dim=8)
    user = f.user_ids[0]
    preds = [f.predict(user, item) for item in f.item_ids[:20]]
    assert all(np.isfinite(p) for p in preds)
    # Reconstruction should land in a sane ratings neighbourhood.
    assert all(-2.0 <= p <= 8.0 for p in preds)
