"""Settings must read the environment at instantiation, not import, time."""

from __future__ import annotations

from pathlib import Path

from kindred.config import Settings


def test_from_env_reads_current_environment(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("KINDRED_SEED", "42")
    assert Settings.from_env().seed == 42
    # A later change is observed by a fresh snapshot — no import-time freezing.
    monkeypatch.setenv("KINDRED_SEED", "99")
    assert Settings.from_env().seed == 99


def test_explicit_root_overrides_env(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("KINDRED_ROOT", "/should/not/be/used")
    settings = Settings.from_env(root=tmp_path)
    assert str(tmp_path) in str(settings.lake_root)
