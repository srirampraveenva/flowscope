from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import flowscope
from flowscope.cli import main
from flowscope.models import LiveModel, ModelLoadError, live_model, load_model
from flowscope.server import Session

MODULE_SRC = textwrap.dedent(
    """
    import numpy as np
    import flowscope

    TARGET = np.array([1.0, -2.0])

    def velocity(x, t):
        return TARGET - x if t < 1 else np.zeros_like(x)

    MODEL = flowscope.live_model(velocity, (2,), "pull", meta={"data_kind": "points"})

    def make_model():
        return MODEL

    def needs_args(scale):
        return MODEL

    def bare_velocity():
        return velocity

    class Holder:
        model = MODEL
    """
)


@pytest.fixture
def user_module(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "usermodels.py"
    path.write_text(MODULE_SRC)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield path
    sys.modules.pop("usermodels", None)


def test_live_model_wraps_a_velocity() -> None:
    model = live_model(lambda x, t: -x, (3, 4), "neg", meta={"data_kind": "image"})
    assert isinstance(model, LiveModel)
    assert model.meta == {"data_kind": "image", "model": "neg"}
    noise = model.sample_noise(2, seed=5)
    assert noise.shape == (2, 3, 4) and noise.dtype == np.float32
    np.testing.assert_array_equal(noise, model.sample_noise(2, seed=5))
    np.testing.assert_allclose(model.velocity(noise, 0.5), -noise)


@pytest.mark.parametrize("bad", ["", "a/b"])
def test_live_model_rejects_bad_names(bad: str) -> None:
    with pytest.raises(ValueError):
        live_model(lambda x, t: x, (2,), bad)


def test_live_model_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        live_model(lambda x, t: x, (0,), "zero")


def test_load_toy_model() -> None:
    assert load_model("gmm:eight_gaussians").name == "gmm:eight_gaussians"


@pytest.mark.parametrize(
    "spec", ["usermodels:MODEL", "usermodels:make_model", "usermodels:Holder.model"]
)
def test_load_from_module(user_module: Path, spec: str) -> None:
    model = load_model(spec)
    assert model.name == "pull"
    assert model.sample_shape == (2,)


def test_load_from_file(user_module: Path) -> None:
    model = load_model(f"{user_module}:make_model")
    assert model.name == "pull"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("nonsense", "expected a toy model name"),
        ("no_such_module_xyz:thing", "cannot import"),
        ("usermodels:missing", "has no attribute"),
        ("usermodels:needs_args", "takes no arguments"),
        ("usermodels:bare_velocity", "not a LiveModel"),
        ("usermodels:TARGET", "not a LiveModel"),
        ("/no/such/file.py:make_model", "no such file"),
    ],
)
def test_load_errors(user_module: Path, spec: str, message: str) -> None:
    with pytest.raises(ModelLoadError, match=message):
        load_model(spec)


def test_session_records_and_branches_a_user_model(user_module: Path) -> None:
    session = Session(models=[load_model("usermodels:make_model")])
    runs = session.record_run({"model": "pull", "solver": "euler", "num_steps": 4})
    ((name, trace),) = runs.items()
    assert trace.meta["model"] == "pull"
    assert trace.meta["data_kind"] == "points"
    branch = session.branch_run(
        {"run": name, "step": 2, "edit": {"kind": "scale", "scale": 2.0}}
    )
    ((bname, btrace),) = branch.items()
    np.testing.assert_allclose(btrace.xs[:2], trace.xs[:2])
    np.testing.assert_allclose(btrace.xs[2], 2.0 * trace.xs[2], rtol=1e-6)
    assert not np.allclose(btrace.final, trace.final)


def test_cli_reports_bad_model(capsys) -> None:
    assert main(["demo", "--model", "no_such_module_xyz:thing"]) == 1
    assert "cannot import" in capsys.readouterr().err


def test_cli_demo_with_user_model(user_module: Path, tmp_path: Path) -> None:
    out = tmp_path / "user.fscope"
    assert main(["demo", "--model", "usermodels:make_model", "--out", str(out)]) == 0
    runs = flowscope.load_traces(out)
    assert set(runs) == {"euler-8", "euler-32", "heun-8", "rk4-8", "reference"}
    assert runs["reference"].meta["model"] == "pull"
