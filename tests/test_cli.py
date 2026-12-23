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


def test_eval_prints_baselines_and_sweep(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("KINDRED_ROOT", str(tmp_path))
    assert main(["eval", "--seeds", "2"]) == 0
    out = capsys.readouterr().out
    for name in ("popular", "top_genre", "graph_off", "graph_on"):
        assert name in out
    assert "only the graph can reach them): 0" in out
    assert "pooled over 2 generated worlds" in out


def test_judge_does_not_print_an_undefined_kappa(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("KINDRED_ROOT", str(tmp_path))
    assert main(["judge"]) == 0
    assert "undefined" in capsys.readouterr().out


def test_unknown_command_errors(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SystemExit):
        main(["nonsense"])


def test_user_defaults_to_one_with_ratings(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("KINDRED_ROOT", str(tmp_path))
    assert main(["recommend", "-k", "3"]) == 0
    assert "for user 0" in capsys.readouterr().out
    assert main(["explain", "--user", "9999", "-k", "3"]) == 0
    assert "user 9999 has no ratings" in capsys.readouterr().out
