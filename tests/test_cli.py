"""Tests for the flowscope command line interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from flowscope import load_traces, record, save_traces
from flowscope.cli import DEMO_RUNS, main
from flowscope.server import toy_module

needs_toy = pytest.mark.skipif(toy_module() is None, reason="flowscope.toy missing")


def _has_diagnostics() -> bool:
    try:
        from flowscope.diagnostics import report  # noqa: F401
    except ImportError:
        return False
    return True


needs_diagnostics = pytest.mark.skipif(
    not _has_diagnostics(), reason="flowscope.diagnostics missing"
)


def _decay(x: np.ndarray, t: float) -> np.ndarray:
    return -x


@pytest.fixture
def small_file(tmp_path: Path) -> Path:
    x0 = np.random.default_rng(0).standard_normal((3, 2))
    runs = {
        "euler-4": record(_decay, x0, solver="euler", num_steps=4, meta={"seed": 0}),
        "reference": record(_decay, x0, solver="rk4", num_steps=40),
    }
    return save_traces(tmp_path / "small.fscope", runs)


def test_no_command_is_usage_error(capsys) -> None:
    with pytest.raises(SystemExit) as info:
        main([])
    assert info.value.code == 2


def test_version(capsys) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert "flowscope" in capsys.readouterr().out


@needs_toy
def test_models(capsys) -> None:
    assert main(["models"]) == 0
    names = capsys.readouterr().out.split()
    assert names == list(toy_module().list_models())
    assert "gmm:glyphs" in names


@needs_toy
def test_demo(tmp_path: Path, capsys) -> None:
    out = tmp_path / "demo.fscope"
    code = main(["demo", "--out", str(out), "--seed", "3", "--batch-size", "2"])
    assert code == 0
    assert str(out) in capsys.readouterr().out
    runs = load_traces(out)
    assert list(runs) == [name for name, _, _ in DEMO_RUNS]
    assert list(runs) == ["euler-8", "euler-32", "heun-8", "rk4-8", "reference"]
    start = runs["euler-8"].xs[0]
    for name, solver, steps in DEMO_RUNS:
        trace = runs[name]
        assert trace.meta["solver"] == solver
        assert trace.num_steps == steps
        assert trace.batch_size == 2
        assert trace.xs.dtype == np.float32
        assert trace.meta["model"] == "gmm:glyphs"
        assert trace.meta["seed"] == 3
        np.testing.assert_array_equal(trace.xs[0], start)


@needs_toy
def test_demo_other_model(tmp_path: Path) -> None:
    name = toy_module().list_models()[0]
    out = tmp_path / "d.fscope"
    assert main(["demo", "--model", name, "--out", str(out), "--batch-size", "1"]) == 0
    assert load_traces(out)["reference"].meta["model"] == name


@needs_toy
def test_demo_unknown_model(tmp_path: Path, capsys) -> None:
    assert main(["demo", "--model", "nope", "--out", str(tmp_path / "x")]) == 1
    assert "unknown model" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_demo_without_toy(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr("flowscope.server.toy_module", lambda: None)
    assert main(["demo", "--out", str(tmp_path / "x.fscope")]) == 1
    assert "flowscope.toy" in capsys.readouterr().err
    assert main(["models"]) == 1


def test_info_manifest(small_file: Path, capsys) -> None:
    assert main(["info", str(small_file)]) == 0
    out = capsys.readouterr().out
    assert "2 run(s)" in out
    assert "euler-4: 4 steps, batch 3, shape 2" in out
    assert "reference: 40 steps" in out
    assert "solver=euler" in out


@needs_diagnostics
def test_info_report(small_file: Path, capsys) -> None:
    from flowscope.diagnostics import report

    assert main(["info", str(small_file)]) == 0
    out = capsys.readouterr().out
    runs = load_traces(small_file)
    assert report(runs["euler-4"], reference=runs["reference"]) in out
    assert report(runs["reference"]) in out
    assert main(["info", str(small_file), "--reference", "euler-4"]) == 0
    out = capsys.readouterr().out
    assert report(runs["reference"], reference=runs["euler-4"]) in out


def test_info_errors(small_file: Path, tmp_path: Path, capsys) -> None:
    assert main(["info", str(tmp_path / "missing.fscope")]) == 1
    assert "no such file" in capsys.readouterr().err
    junk = tmp_path / "junk.fscope"
    junk.write_bytes(b"junk")
    assert main(["info", str(junk)]) == 1
    assert "cannot read" in capsys.readouterr().err
    assert main(["info", str(small_file), "--reference", "nope"]) == 1
    assert "no run" in capsys.readouterr().err


@needs_toy
@needs_diagnostics
def test_demo_then_info(tmp_path: Path, capsys) -> None:
    out = tmp_path / "demo.fscope"
    assert main(["demo", "--out", str(out), "--batch-size", "2"]) == 0
    assert main(["info", str(out)]) == 0
    text = capsys.readouterr().out
    for name, _, _ in DEMO_RUNS:
        assert f"== {name}" in text


def test_serve_loads_files_and_models(monkeypatch, small_file: Path) -> None:
    calls = {}

    def fake_serve(**kwargs):
        calls.update(kwargs)

    monkeypatch.setattr("flowscope.server.serve", fake_serve)
    code = main(
        ["serve", str(small_file), str(small_file), "--port", "0", "--no-browser"]
    )
    assert code == 0
    assert list(calls["traces"]) == ["euler-4", "reference", "euler-4-2", "reference-2"]
    assert calls["models"] == []
    assert calls["open_browser"] is False
    assert calls["port"] == 0
    assert calls["host"] == "127.0.0.1"


@needs_toy
def test_serve_attaches_models(monkeypatch) -> None:
    calls = {}
    monkeypatch.setattr("flowscope.server.serve", lambda **kw: calls.update(kw))
    assert main(["serve", "--model", "gmm:glyphs", "--no-browser"]) == 0
    assert [m.name for m in calls["models"]] == ["gmm:glyphs"]
    assert main(["serve", "--no-browser"]) == 0
    assert [m.name for m in calls["models"]] == list(toy_module().list_models())


def test_serve_errors(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr("flowscope.server.serve", lambda **kw: None)
    assert main(["serve", str(tmp_path / "missing.fscope")]) == 1
    assert "no such file" in capsys.readouterr().err
    if toy_module() is not None:
        assert main(["serve", "--model", "nope"]) == 1
        assert "unknown model" in capsys.readouterr().err
