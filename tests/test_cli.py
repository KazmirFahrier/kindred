"""CLI entrypoint smoke tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from kindred.cli import main


def test_pipeline_command(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("KINDRED_ROOT", str(tmp_path))
    rc = main(["pipeline"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "pipeline complete" in out
    assert "entities" in out


def test_graph_command(tmp_path: Path, monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("KINDRED_ROOT", str(tmp_path))
    rc = main(["graph"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "taste graph built" in out
    assert "cross_domain_bridges" in out


def test_unknown_command_errors(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SystemExit):
        main(["nonsense"])
