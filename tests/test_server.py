"""Tests for the live server: Session logic and the HTTP API."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flowscope import __version__, record, server
from flowscope import diagnostics as dg
from flowscope.server import (
    MAX_BODY_BYTES,
    MAX_SENSITIVITY_STEPS,
    ApiError,
    LiveModel,
    Session,
    apply_edit,
    make_server,
    record_model_run,
)
from flowscope.trace import Trace, from_bytes


class FakeModel:
    """A small analytic model: straight paths to a fixed target per element."""

    def __init__(self, name: str = "fake", shape: tuple[int, ...] = (2, 3)) -> None:
        self.name = name
        self.sample_shape = shape
        self.meta = {"data_kind": "vector", "value_range": [-2, 2]}
        self.target = np.linspace(-1.0, 1.0, int(np.prod(shape))).reshape(shape)
        self.calls = 0

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        self.calls += 1
        return (self.target - x) / max(1.0 - t, 1e-3) * 0.5 + np.sin(t)

    def sample_noise(self, batch_size: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((batch_size, *self.sample_shape)).astype(np.float32)


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def session(model: FakeModel) -> Session:
    return Session(models=[model])


def _status(fn: Any, *args: Any) -> int:
    with pytest.raises(ApiError) as info:
        fn(*args)
    return info.value.status


# Session --------------------------------------------------------------------


def test_fake_model_satisfies_protocol(model: FakeModel) -> None:
    assert isinstance(model, LiveModel)


def test_health(session: Session) -> None:
    h = session.health()
    assert h["ok"] is True and h["live"] is True
    assert h["version"] == __version__
    assert h["models"] == ["fake"]
    assert h["solvers"] == ["euler", "midpoint", "heun", "rk4"]
    assert h["schedules"] == ["uniform", "shifted", "cosine"]
    assert h["runs"] == []
    assert Session().health()["live"] is False


def test_record_defaults(session: Session, model: FakeModel) -> None:
    out = session.record_run({})
    ((name, trace),) = out.items()
    assert name == "heun-20"
    assert trace.xs.shape == (21, 8, 2, 3)
    assert trace.xs.dtype == np.float32
    assert trace.meta["model"] == "fake"
    assert trace.meta["seed"] == 0
    assert trace.meta["data_kind"] == "vector"
    assert trace.meta["solver"] == "heun"
    np.testing.assert_array_equal(trace.xs[0], model.sample_noise(8, 0))
    assert list(session.runs) == ["heun-20"]


def test_record_options_and_unique_names(session: Session) -> None:
    body = {
        "model": "fake",
        "solver": "rk4",
        "num_steps": 4,
        "schedule": "shifted",
        "schedule_kwargs": {"shift": 2.0},
        "seed": 3,
        "batch_size": 2,
    }
    a = session.record_run(body)
    b = session.record_run(body)
    c = session.record_run({**body, "name": "mine"})
    d = session.record_run({**body, "name": "mine"})
    assert list(a) == ["rk4-4"] and list(b) == ["rk4-4-2"]
    assert list(c) == ["mine"] and list(d) == ["mine-2"]
    trace = a["rk4-4"]
    assert trace.num_steps == 4 and trace.batch_size == 2
    assert trace.meta["schedule"] == "shifted"
    assert trace.meta["schedule_kwargs"] == {"shift": 2.0}
    np.testing.assert_array_equal(trace.xs, b["rk4-4-2"].xs)
    assert list(session.runs) == ["rk4-4", "rk4-4-2", "mine", "mine-2"]


@pytest.mark.parametrize(
    "body",
    [
        {"solver": "dopri"},
        {"schedule": "linear"},
        {"num_steps": 0},
        {"num_steps": 1001},
        {"num_steps": 2.5},
        {"num_steps": True},
        {"num_steps": "10"},
        {"batch_size": 0},
        {"batch_size": 257},
        {"seed": -1},
        {"schedule_kwargs": {"shift": "x"}},
        {"schedule_kwargs": {"bogus": 1.0}},
        {"schedule": "shifted", "schedule_kwargs": {"shift": -1.0}},
        {"schedule_kwargs": [1]},
        {"name": "a/b"},
        {"name": 3},
        {"model": 5},
    ],
)
def test_record_bad_input(session: Session, body: dict) -> None:
    assert _status(session.record_run, body) == 400
    assert session.runs == {}


def test_record_errors(session: Session) -> None:
    assert _status(session.record_run, {"model": "nope"}) == 404
    assert _status(session.record_run, []) == 400
    assert _status(Session().record_run, {}) == 409
    two = Session(models=[FakeModel("a"), FakeModel("b")])
    assert _status(two.record_run, {}) == 400
    assert list(two.record_run({"model": "b", "num_steps": 2})) == ["heun-2"]


def test_record_compare_reproducible(session: Session) -> None:
    """A run recorded twice from the same seed is bit-identical."""
    a = session.record_run({"solver": "euler", "num_steps": 5, "seed": 7})
    b = session.record_run({"solver": "euler", "num_steps": 5, "seed": 7})
    np.testing.assert_array_equal(a["euler-5"].xs, b["euler-5-2"].xs)


@pytest.fixture
def base(session: Session) -> Trace:
    return session.record_run(
        {"solver": "heun", "num_steps": 6, "batch_size": 3, "name": "base"}
    )["base"]


def test_branch_noise(session: Session, base: Trace) -> None:
    out = session.branch_run(
        {"run": "base", "step": 2, "edit": {"kind": "noise", "scale": 0.5, "seed": 1}}
    )
    ((name, trace),) = out.items()
    assert name == "base@2"
    assert trace.xs.dtype == np.float32
    np.testing.assert_array_equal(trace.xs[:2], base.xs[:2])
    np.testing.assert_array_equal(trace.vs[:2], base.vs[:2])
    rng = np.random.default_rng(1)
    expected = base.xs[2].astype(np.float64) + 0.5 * rng.standard_normal(
        base.xs[2].shape
    )
    np.testing.assert_allclose(trace.xs[2], expected, rtol=1e-6)
    assert not np.allclose(trace.xs[-1], base.xs[-1])
    m = trace.meta
    assert m["branched_from_step"] == 2
    assert m["parent"] == "base"
    assert m["model"] == "fake"
    assert m["edit"]["kind"] == "noise"
    assert list(session.runs) == ["base", "base@2"]
    again = session.branch_run(
        {"run": "base", "step": 2, "edit": {"kind": "noise", "scale": 0.5, "seed": 1}}
    )
    assert list(again) == ["base@2-2"]
    np.testing.assert_array_equal(again["base@2-2"].xs, trace.xs)


def test_branch_scale_mask_samples(session: Session, base: Trace) -> None:
    mask = [1, 0, 0.5, 0, 0, 0]
    out = session.branch_run(
        {
            "run": "base",
            "step": 3,
            "edit": {"kind": "scale", "scale": 2.0, "mask": mask, "samples": [1]},
            "name": "custom",
        }
    )
    trace = out["custom"]
    x = base.xs[3].astype(np.float64)
    m = np.asarray(mask, dtype=np.float64).reshape(2, 3)
    expected = x.copy()
    expected[1] = x[1] + m * (2.0 * x[1] - x[1])
    np.testing.assert_allclose(trace.xs[3], expected, rtol=1e-6)
    # Samples that were not edited follow their original path.
    np.testing.assert_allclose(trace.xs[:, [0, 2]], base.xs[:, [0, 2]], atol=1e-5)
    assert not np.allclose(trace.xs[-1, 1], base.xs[-1, 1])


def test_branch_set_and_step_zero(session: Session, base: Trace) -> None:
    values = np.arange(18, dtype=np.float64) / 10.0
    out = session.branch_run(
        {"run": "base", "step": 0, "edit": {"kind": "set", "values": values.tolist()}}
    )
    trace = out["base@0"]
    np.testing.assert_allclose(trace.xs[0], values.reshape(3, 2, 3), rtol=1e-6)


def test_branch_last_step(session: Session, base: Trace) -> None:
    out = session.branch_run(
        {"run": "base", "step": 6, "edit": {"kind": "scale", "scale": 0.0}}
    )
    trace = out["base@6"]
    np.testing.assert_array_equal(trace.xs[:6], base.xs[:6])
    np.testing.assert_array_equal(trace.xs[6], np.zeros_like(base.xs[6]))
    assert trace.meta["branched_from_step"] == 6


def test_branch_of_branch(session: Session, base: Trace) -> None:
    session.branch_run(
        {"run": "base", "step": 1, "edit": {"kind": "scale", "scale": 1.1}}
    )
    out = session.branch_run(
        {"run": "base@1", "step": 4, "edit": {"kind": "scale", "scale": 0.9}}
    )
    assert list(out) == ["base@1@4"]
    assert out["base@1@4"].meta["parent"] == "base@1"


@pytest.mark.parametrize(
    "body",
    [
        {"run": "base", "step": 7, "edit": {"kind": "scale", "scale": 1}},
        {"run": "base", "step": -1, "edit": {"kind": "scale", "scale": 1}},
        {"run": "base", "edit": {"kind": "scale", "scale": 1}},
        {"run": "base", "step": 1},
        {"run": "base", "step": 1, "edit": {"kind": "blur"}},
        {"run": "base", "step": 1, "edit": {"kind": "noise"}},
        {"run": "base", "step": 1, "edit": {"kind": "scale", "scale": "big"}},
        {"run": "base", "step": 1, "edit": {"kind": "set", "values": [1, 2]}},
        {"run": "base", "step": 1, "edit": {"kind": "scale", "scale": 1, "mask": [1]}},
        {
            "run": "base",
            "step": 1,
            "edit": {"kind": "scale", "scale": 1, "mask": [2, 0, 0, 0, 0, 0]},
        },
        {
            "run": "base",
            "step": 1,
            "edit": {"kind": "scale", "scale": 1, "samples": [3]},
        },
        {
            "run": "base",
            "step": 1,
            "edit": {"kind": "scale", "scale": 1, "samples": "0"},
        },
        {"run": 4, "step": 1, "edit": {"kind": "scale", "scale": 1}},
        {
            "run": "base",
            "step": 1,
            "edit": {"kind": "scale", "scale": 1},
            "name": "a/b",
        },
        {"run": "base", "step": 1, "edit": {"kind": "scale", "scale": 1e308}},
    ],
)
def test_branch_bad_input(session: Session, base: Trace, body: dict) -> None:
    assert _status(session.branch_run, body) == 400
    assert list(session.runs) == ["base"]


def test_branch_errors(session: Session, base: Trace) -> None:
    edit = {"kind": "scale", "scale": 1.0}
    assert _status(session.branch_run, {"run": "nope", "step": 0, "edit": edit}) == 404
    no_model = Session(runs={"base": base})
    assert _status(no_model.branch_run, {"run": "base", "step": 0, "edit": edit}) == 409
    other = Session(runs={"base": base}, models=[FakeModel("other")])
    assert _status(other.branch_run, {"run": "base", "step": 0, "edit": edit}) == 409
    plain = record(lambda x, t: -x, np.ones((1, 2)), num_steps=2)
    s = Session(runs={"plain": plain}, models=[FakeModel()])
    assert _status(s.branch_run, {"run": "plain", "step": 0, "edit": edit}) == 409


def test_apply_edit_direct() -> None:
    x = np.ones((2, 3))
    np.testing.assert_array_equal(apply_edit(x, {"kind": "scale", "scale": 3}), 3 * x)
    out = apply_edit(x, {"kind": "set", "values": [0] * 6, "mask": [1, 0, 1]})
    np.testing.assert_array_equal(out, [[0, 1, 0], [0, 1, 0]])


def test_compare(session: Session, base: Trace, model: FakeModel) -> None:
    out = session.compare_run(
        {
            "run": "base",
            "configs": [
                {"solver": "euler", "num_steps": 10},
                {"solver": "heun", "num_steps": 6},
                {"solver": "euler", "num_steps": 10},
            ],
            "reference": {"solver": "rk4", "num_steps": 50},
        }
    )
    assert list(out) == ["base", "euler-10", "heun-6", "euler-10-2", "reference"]
    assert out["base"] is base
    for name in ("euler-10", "heun-6", "reference"):
        trace = out[name]
        assert trace.meta["compare_group"] == "base"
        assert trace.meta["model"] == "fake"
        assert trace.meta["seed"] == 0
        np.testing.assert_array_equal(trace.xs[0], base.xs[0])
    assert out["reference"].num_steps == 50
    assert out["reference"].meta["solver"] == "rk4"
    # Same settings as the original reproduce it exactly.
    np.testing.assert_array_equal(out["heun-6"].xs, base.xs)
    # Compare results are kept under the names they were returned with.
    assert list(session.runs) == list(out)
    assert session.runs["euler-10-2"] is out["euler-10-2"]
    # A second compare gets fresh names, and its runs can be branched.
    again = session.compare_run(
        {"run": "base", "configs": [{"solver": "euler", "num_steps": 10}]}
    )
    assert list(again) == ["base", "euler-10-3", "reference-2"]
    edit = {"kind": "noise", "scale": 0.1}
    branched = session.branch_run({"run": "euler-10-3", "step": 2, "edit": edit})
    assert list(branched) == ["euler-10-3@2"]


def test_compare_failure_keeps_nothing(session: Session, base: Trace) -> None:
    class Exploding(FakeModel):
        def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
            return np.full_like(x, np.inf)

    s = Session(runs={"base": base}, models=[Exploding()])
    body = {"run": "base", "configs": [{"solver": "euler", "num_steps": 2}]}
    assert _status(s.compare_run, body) == 400
    assert list(s.runs) == ["base"]


def test_compare_default_reference(session: Session, base: Trace) -> None:
    out = session.compare_run({"run": "base", "configs": []})
    assert list(out) == ["base", "reference"]
    assert out["reference"].meta["solver"] == "rk4"
    assert out["reference"].num_steps == 100
    out = session.compare_run({"run": "base", "configs": [], "reference": None})
    assert list(out) == ["base"]


def test_compare_errors(session: Session, base: Trace) -> None:
    assert _status(session.compare_run, {"run": "nope", "configs": []}) == 404
    assert _status(Session(runs={"base": base}).compare_run, {"run": "base"}) == 409
    bad = [
        {"run": "base", "configs": {}},
        {"run": "base", "configs": [{"solver": "euler"}]},
        {"run": "base", "configs": [{"solver": "x", "num_steps": 2}]},
        {"run": "base", "configs": [{"solver": "euler", "num_steps": 5000}]},
        {"run": "base", "configs": [{"solver": "euler", "num_steps": 2}] * 17},
        {"run": "base", "configs": [], "reference": {"solver": "rk4"}},
        {"run": "base", "configs": [3]},
    ]
    for body in bad:
        assert _status(session.compare_run, body) == 400, body


def test_sensitivity(session: Session, base: Trace) -> None:
    out = session.sensitivity_run({"run": "base"})
    assert out["run"] == "base"
    assert out["steps"] == list(range(base.num_steps))
    np.testing.assert_allclose(out["t"], base.ts[:-1])
    assert len(out["per_sample"]) == base.num_steps
    assert all(len(row) == base.batch_size for row in out["per_sample"])
    np.testing.assert_allclose(out["mean"], np.mean(out["per_sample"], axis=1))
    assert all(v > 0 for v in out["mean"])
    # Matches the library function on the float64 trace.
    model = session.models["fake"]
    expected = dg.sensitivity(model.velocity, base, 0.05, 0)
    np.testing.assert_allclose(out["per_sample"], expected, rtol=1e-3)
    json.dumps(out)

    sub = session.sensitivity_run(
        {"run": "base", "steps": [4, 0, 4], "scale": 0.1, "seed": 3}
    )
    assert sub["steps"] == [0, 4]
    assert len(sub["per_sample"]) == 2


def test_sensitivity_subsamples_long_runs(session: Session) -> None:
    session.record_run({"solver": "euler", "num_steps": 120, "name": "long"})
    out = session.sensitivity_run({"run": "long"})
    assert len(out["steps"]) == MAX_SENSITIVITY_STEPS
    assert out["steps"][0] == 0 and out["steps"][-1] == 119


def test_sensitivity_errors(session: Session, base: Trace) -> None:
    assert _status(session.sensitivity_run, {"run": "nope"}) == 404
    assert _status(Session(runs={"base": base}).sensitivity_run, {"run": "base"}) == 409
    bad = [
        {"run": "base", "scale": 0},
        {"run": "base", "scale": -1},
        {"run": "base", "scale": "x"},
        {"run": "base", "seed": -1},
        {"run": "base", "steps": []},
        {"run": "base", "steps": [6]},
        {"run": "base", "steps": [-1]},
        {"run": "base", "steps": [0.5]},
        {"run": "base", "steps": 3},
        {"run": "base", "steps": list(range(6)) * 9},
    ]
    for body in bad:
        assert _status(session.sensitivity_run, body) == 400, body


def test_sensitivity_work_cap(
    session: Session, base: Trace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "MAX_SENSITIVITY_WORK", 100)
    assert _status(session.sensitivity_run, {"run": "base"}) == 400
    assert session.sensitivity_run({"run": "base", "steps": [5]})["steps"] == [5]


class PlaneModel(FakeModel):
    """Rotation field in the plane: v = (-y, x) * (1 + t)."""

    def __init__(self) -> None:
        super().__init__("plane", (2,))

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        return np.stack([-x[:, 1], x[:, 0]], axis=1) * (1 + t)


def test_velocity_field() -> None:
    s = Session(models=[PlaneModel()])
    out = s.velocity_field({"t": 0.5, "bounds": [-1, 1, -2, 2], "grid": 3})
    assert out["t"] == 0.5 and out["grid"] == 3
    assert out["bounds"] == [-1, 1, -2, 2]
    # Rows run over y, columns over x.
    np.testing.assert_allclose(out["u"], [[3, 3, 3], [0, 0, 0], [-3, -3, -3]])
    np.testing.assert_allclose(out["v"], [[-1.5, 0, 1.5]] * 3)
    default = s.velocity_field({"model": "plane", "t": 0, "bounds": [0, 1, 0, 1]})
    assert default["grid"] == 24 and len(default["u"]) == 24
    json.dumps(out)


def test_velocity_field_errors(session: Session) -> None:
    assert _status(Session().velocity_field, {"t": 0.5}) == 409
    s = Session(models=[PlaneModel(), FakeModel()])
    ok = {"model": "plane", "t": 0.5, "bounds": [-1, 1, -1, 1]}
    assert _status(s.velocity_field, {**ok, "model": "nope"}) == 404
    bad = [
        {k: v for k, v in ok.items() if k != "model"},
        {**ok, "model": "fake"},
        {**ok, "t": 1.5},
        {**ok, "t": None},
        {**ok, "bounds": [0, 0, 0, 1]},
        {**ok, "bounds": [0, 1, 0]},
        {**ok, "bounds": [0, 1, 0, "x"]},
        {**ok, "bounds": None},
        {**ok, "grid": 1},
        {**ok, "grid": 65},
    ]
    for body in bad:
        assert _status(s.velocity_field, body) == 400, body


def test_diverging_model_gives_400() -> None:
    class Exploding(FakeModel):
        def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
            return np.full_like(x, np.inf)

    s = Session(models=[Exploding()])
    assert _status(s.record_run, {"num_steps": 2}) == 400


def test_record_model_run_rounds_noise(model: FakeModel) -> None:
    noise = np.random.default_rng(0).standard_normal((2, 2, 3))
    trace = record_model_run(model, solver="euler", num_steps=3, x0=noise)
    np.testing.assert_array_equal(trace.xs[0], noise.astype(np.float32))
    assert trace.meta["model"] == "fake"


def test_session_initial_runs_unique_and_attach(base: Trace) -> None:
    s = Session(runs={"a": base})
    assert s.add_run("a", base) == "a-2"
    assert s.add_run("a", base) == "a-3"
    with pytest.raises(ApiError):
        s.add_run("x/y", base)
    assert s.attach_models_from_meta() == []  # "fake" is not a toy model


# HTTP -----------------------------------------------------------------------


class Client:
    def __init__(self, base_url: str) -> None:
        self.base = base_url

    def request(
        self, method: str, path: str, body: Any = None, raw: bytes | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        data = (
            raw
            if raw is not None
            else (None if body is None else json.dumps(body).encode())
        )
        req = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as err:
            return err.code, dict(err.headers), err.read()

    def get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        return self.request("GET", path)

    def post(self, path: str, body: Any) -> tuple[int, dict[str, str], bytes]:
        return self.request("POST", path, body)


def _start(session: Session, viewer_dir: Path) -> Iterator[Client]:
    server = make_server(session, port=0, viewer_dir=viewer_dir)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield Client(f"http://{host}:{port}")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def viewer_dir(tmp_path: Path) -> Path:
    root = tmp_path / "viewer"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><title>viewer</title>")
    (root / "assets" / "app.js").write_text("console.log(1)")
    (root / "assets" / "app.css").write_text("body{}")
    (root / "assets" / "logo.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("secret")
    return root


@pytest.fixture
def client(session: Session, viewer_dir: Path) -> Iterator[Client]:
    yield from _start(session, viewer_dir)


def _json(resp: tuple[int, dict[str, str], bytes]) -> Any:
    return json.loads(resp[2])


def test_http_health(client: Client) -> None:
    status, headers, body = client.get("/api/health")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    assert "Access-Control-Allow-Origin" not in headers
    payload = json.loads(body)
    assert payload["live"] is True and payload["models"] == ["fake"]


def test_http_record_trace_branch_compare(client: Client) -> None:
    status, _, _ = client.get("/api/trace")
    assert status == 404

    status, headers, body = client.post(
        "/api/record", {"solver": "euler", "num_steps": 4, "batch_size": 2}
    )
    assert status == 200
    assert headers["Content-Type"] == "application/octet-stream"
    runs = from_bytes(body)
    assert list(runs) == ["euler-4"]
    assert runs["euler-4"].xs.dtype == np.float32

    status, _, body = client.post(
        "/api/branch",
        {
            "run": "euler-4",
            "step": 1,
            "edit": {"kind": "noise", "scale": 0.1, "seed": 2},
        },
    )
    assert status == 200
    branched = from_bytes(body)
    assert list(branched) == ["euler-4@1"]
    assert branched["euler-4@1"].meta["parent"] == "euler-4"

    status, _, body = client.post(
        "/api/compare",
        {
            "run": "euler-4",
            "configs": [{"solver": "rk4", "num_steps": 2}],
            "reference": {"solver": "rk4", "num_steps": 20},
        },
    )
    assert status == 200
    assert list(from_bytes(body)) == ["euler-4", "rk4-2", "reference"]

    held = ["euler-4", "euler-4@1", "rk4-2", "reference"]
    status, _, body = client.get("/api/trace")
    assert status == 200
    assert list(from_bytes(body)) == held
    assert _json(client.get("/api/health"))["runs"] == held


def test_http_sensitivity_and_field(viewer_dir: Path) -> None:
    s = Session(models=[PlaneModel()])
    s.record_run({"solver": "euler", "num_steps": 4, "batch_size": 3, "name": "p"})
    for client in _start(s, viewer_dir):
        status, headers, body = client.post(
            "/api/sensitivity", {"run": "p", "scale": 0.1}
        )
        assert status == 200
        assert headers["Content-Type"] == "application/json"
        out = json.loads(body)
        assert out["steps"] == [0, 1, 2, 3]
        assert len(out["per_sample"][0]) == 3
        assert client.post("/api/sensitivity", {"run": "nope"})[0] == 404
        assert client.post("/api/sensitivity", {"run": "p", "scale": 0})[0] == 400

        status, headers, body = client.post(
            "/api/field", {"t": 0.25, "bounds": [-1, 1, -1, 1], "grid": 5}
        )
        assert status == 200
        assert headers["Content-Type"] == "application/json"
        field = json.loads(body)
        assert len(field["u"]) == 5 and len(field["v"][0]) == 5
        assert client.post("/api/field", {"t": 0.25, "grid": 5})[0] == 400
        assert client.get("/api/field")[0] == 405


def test_http_errors(client: Client) -> None:
    status, headers, body = client.post("/api/record", {"solver": "nope"})
    assert status == 400
    assert headers["Content-Type"] == "application/json"
    assert "solver" in json.loads(body)["error"]

    assert client.post("/api/record", {"model": "nope"})[0] == 404
    assert client.post("/api/branch", {"run": "nope", "step": 0, "edit": {}})[0] == 404
    assert client.post("/api/compare", {"run": "nope"})[0] == 404
    assert client.request("POST", "/api/record", raw=b"{not json")[0] == 400
    assert client.request("POST", "/api/record", raw=b"[1, 2]")[0] == 400
    assert client.get("/api/nothing")[0] == 404
    assert client.get("/api/record")[0] == 405
    assert client.post("/api/health", {})[0] == 405
    assert client.post("/index.html", {})[0] == 405
    assert "error" in _json(client.get("/api/nothing"))


def test_http_no_model_409(viewer_dir: Path) -> None:
    trace = record(lambda x, t: -x, np.ones((1, 2)), num_steps=2, meta={"model": "m"})
    for client in _start(Session(runs={"main": trace}), viewer_dir):
        assert client.post("/api/record", {})[0] == 409
        edit = {"kind": "scale", "scale": 1}
        assert (
            client.post("/api/branch", {"run": "main", "step": 0, "edit": edit})[0]
            == 409
        )
        assert client.post("/api/compare", {"run": "main"})[0] == 409
        assert client.post("/api/sensitivity", {"run": "main"})[0] == 409
        assert client.post("/api/field", {"t": 0.5})[0] == 409
        status, _, body = client.get("/api/trace")
        assert status == 200 and list(from_bytes(body)) == ["main"]
        assert _json(client.get("/api/health"))["live"] is False


def test_http_body_too_large(client: Client) -> None:
    host_port = client.base.removeprefix("http://")
    conn = http.client.HTTPConnection(host_port, timeout=10)
    conn.putrequest("POST", "/api/record")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 413
    assert "error" in json.loads(resp.read())
    conn.close()


def test_http_missing_content_length(client: Client) -> None:
    host_port = client.base.removeprefix("http://")
    conn = http.client.HTTPConnection(host_port, timeout=10)
    conn.putrequest("POST", "/api/record")
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 400
    conn.close()


def test_http_static_files(client: Client) -> None:
    status, headers, body = client.get("/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"viewer" in body
    assert client.get("/index.html")[2] == body
    status, headers, body = client.get("/assets/app.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert body == b"console.log(1)"
    assert client.get("/assets/app.css")[1]["Content-Type"].startswith("text/css")
    assert client.get("/assets/logo.svg")[1]["Content-Type"] == "image/svg+xml"
    assert client.get("/assets/missing.js")[0] == 404
    assert client.get("/assets/app.js?v=1")[0] == 200


@pytest.mark.parametrize(
    "path",
    [
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/assets/%2e%2e/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/%2e%2e%5csecret.txt",
        "/assets/%00app.js",
    ],
)
def test_http_no_path_traversal(client: Client, viewer_dir: Path, path: str) -> None:
    host_port = client.base.removeprefix("http://")
    conn = http.client.HTTPConnection(host_port, timeout=10)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    assert resp.status == 404
    assert "error" in json.loads(body)


def test_http_missing_viewer(session: Session, tmp_path: Path) -> None:
    for client in _start(session, tmp_path / "no-viewer"):
        status, headers, body = client.get("/")
        assert status == 200
        assert headers["Content-Type"].startswith("text/html")
        assert b"npm run build" in body
        assert client.get("/assets/app.js")[0] == 404
        assert client.get("/api/health")[0] == 200


def test_http_keeps_working_after_error(client: Client) -> None:
    for _ in range(3):
        assert client.post("/api/record", {"num_steps": 0})[0] == 400
        assert client.post("/api/record", {"num_steps": 2, "batch_size": 1})[0] == 200


# Integration with the toy models ----------------------------------------------


def test_toy_integration(tmp_path: Path, viewer_dir: Path) -> None:
    toy = pytest.importorskip("flowscope.toy")
    if not hasattr(toy, "get_model"):
        pytest.skip("flowscope.toy is not complete")
    name = toy.list_models()[0]
    model = toy.get_model(name)
    assert isinstance(model, LiveModel)
    trace = record_model_run(model, solver="heun", num_steps=4, batch_size=2)
    loaded = Session(runs={"main": trace})
    assert loaded.attach_models_from_meta() == [name]
    for client in _start(loaded, viewer_dir):
        assert _json(client.get("/api/health"))["models"] == [name]
        edit = {"kind": "noise", "scale": 0.2, "seed": 0}
        status, _, body = client.post(
            "/api/branch", {"run": "main", "step": 2, "edit": edit}
        )
        assert status == 200
        out = from_bytes(body)["main@2"]
        assert out.xs.shape == trace.xs.shape
        status, _, body = client.post(
            "/api/record", {"model": name, "num_steps": 3, "batch_size": 2}
        )
        assert status == 200
        assert from_bytes(body)["heun-3"].meta["model"] == name
