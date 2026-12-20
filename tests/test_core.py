"""Tests for schedules, solvers, recorder and the trace format."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from flowscope import (
    SOLVERS,
    StepInfo,
    Trace,
    branch,
    get_schedule,
    get_solver,
    load_trace,
    load_traces,
    read_manifest,
    record,
    resume,
    save_traces,
)
from flowscope.schedules import cosine, shifted, uniform, validate_schedule
from flowscope.trace import FORMAT_VERSION, from_bytes, is_trace_file, to_bytes


def decay(x: np.ndarray, t: float) -> np.ndarray:
    """Velocity of dx/dt = -x, solved by x(t) = x(0) exp(-t)."""
    return -x


def linear_flow(x: np.ndarray, t: float) -> np.ndarray:
    """A velocity that depends on t and x, used to check branching."""
    return np.sin(3.0 * t) - 0.5 * x


@pytest.fixture
def x0() -> np.ndarray:
    return np.random.default_rng(0).standard_normal((4, 3))


# Schedules ------------------------------------------------------------------


@pytest.mark.parametrize("name", ["uniform", "shifted", "cosine"])
@pytest.mark.parametrize("n", [1, 2, 7, 50])
def test_schedule_endpoints_and_monotone(name: str, n: int) -> None:
    ts = get_schedule(name, n)
    assert ts.dtype == np.float64
    assert ts.shape == (n + 1,)
    assert ts[0] == 0.0 and ts[-1] == 1.0
    assert np.all(np.diff(ts) > 0)


def test_shift_one_is_uniform() -> None:
    np.testing.assert_allclose(shifted(13, shift=1.0), uniform(13), atol=1e-15)


def test_shift_spends_steps_near_noise() -> None:
    ts = shifted(10, shift=3.0)
    assert np.diff(ts)[0] < np.diff(uniform(10))[0]
    assert np.diff(ts)[-1] > np.diff(uniform(10))[-1]


def test_cosine_is_symmetric() -> None:
    ts = cosine(10)
    np.testing.assert_allclose(ts, 1.0 - ts[::-1], atol=1e-15)


def test_schedule_kwargs_pass_through() -> None:
    np.testing.assert_allclose(
        get_schedule("shifted", 8, shift=2.0), shifted(8, shift=2.0)
    )


@pytest.mark.parametrize("n", [0, -1, 2.5])
def test_schedule_bad_steps(n: float) -> None:
    with pytest.raises(ValueError):
        uniform(n)  # type: ignore[arg-type]


def test_schedule_errors() -> None:
    with pytest.raises(ValueError, match="unknown schedule"):
        get_schedule("linear", 4)
    with pytest.raises(ValueError, match="positive"):
        shifted(4, shift=0.0)
    with pytest.raises(ValueError):
        validate_schedule(np.array([0.0]))
    with pytest.raises(ValueError):
        validate_schedule(np.array([0.0, 0.5, 0.5, 1.0]))
    with pytest.raises(ValueError):
        validate_schedule(np.array([-0.1, 1.0]))
    with pytest.raises(ValueError):
        validate_schedule(np.array([0.0, 1.1]))
    with pytest.raises(ValueError):
        validate_schedule(np.zeros((2, 2)))


# Solvers --------------------------------------------------------------------


def _decay_error(solver: str, num_steps: int) -> float:
    x0 = np.array([[1.0, -2.0]])
    trace = record(decay, x0, solver=solver, num_steps=num_steps)
    exact = x0 * np.exp(-1.0)
    return float(np.max(np.abs(trace.final - exact)))


@pytest.mark.parametrize(
    "solver,order", [("euler", 1), ("midpoint", 2), ("heun", 2), ("rk4", 4)]
)
def test_solver_convergence_order(solver: str, order: int) -> None:
    ratio = _decay_error(solver, 10) / _decay_error(solver, 20)
    measured = np.log2(ratio)
    assert abs(measured - order) < 0.25, measured
    assert get_solver(solver).order == order


def test_solver_registry() -> None:
    assert set(SOLVERS) == {"euler", "midpoint", "heun", "rk4"}
    for name, solver in SOLVERS.items():
        assert solver.name == name
    with pytest.raises(ValueError, match="unknown solver"):
        get_solver("dopri5")


@pytest.mark.parametrize("name", list(SOLVERS))
def test_solver_step_first_eval_at_t0(name: str) -> None:
    solver = get_solver(name)
    x = np.ones((2, 2))
    result = solver(decay, x, 0.25, 0.5)
    assert result.nfe == solver.nfe_per_step
    assert result.evaluations[0].t == 0.25
    assert result.evaluations[-1].t <= 0.5
    assert result.x_next.shape == x.shape


def test_solver_rejects_bad_velocity_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        record(lambda x, t: x[:, :1], np.ones((2, 3)), num_steps=2)


# Recorder -------------------------------------------------------------------


@pytest.mark.parametrize("name", list(SOLVERS))
def test_record_shapes_and_nfe(name: str, x0: np.ndarray) -> None:
    trace = record(decay, x0, solver=name, num_steps=5)
    k = SOLVERS[name].nfe_per_step
    assert trace.ts.shape == (6,)
    assert trace.xs.shape == (6, 4, 3)
    assert trace.vs.shape == (5, 4, 3)
    np.testing.assert_array_equal(trace.nfe, np.full(5, k))
    assert trace.total_nfe == 5 * k
    assert trace.num_steps == 5
    assert trace.batch_size == 4
    assert trace.sample_shape == (3,)
    np.testing.assert_array_equal(trace.xs[0], x0)
    np.testing.assert_allclose(trace.vs, -trace.xs[:-1])
    assert trace.stage_ts is None and trace.stage_vs is None


@pytest.mark.parametrize("name", list(SOLVERS))
def test_record_stages(name: str, x0: np.ndarray) -> None:
    trace = record(decay, x0, solver=name, num_steps=4, record_stages=True)
    k = SOLVERS[name].nfe_per_step
    assert trace.stage_ts.shape == (4, k)
    assert trace.stage_vs.shape == (4, k, 4, 3)
    np.testing.assert_allclose(trace.stage_ts[:, 0], trace.ts[:-1])
    np.testing.assert_allclose(trace.stage_vs[:, 0], trace.vs)


def test_record_image_shaped_state() -> None:
    x0 = np.random.default_rng(1).standard_normal((2, 3, 4, 5))
    trace = record(decay, x0, solver="heun", num_steps=3)
    assert trace.xs.shape == (4, 2, 3, 4, 5)
    assert trace.sample_shape == (3, 4, 5)


def test_record_probes(x0: np.ndarray) -> None:
    seen: list[StepInfo] = []

    def probe(info: StepInfo) -> np.ndarray:
        seen.append(info)
        return info.x1_hat.sum(axis=1)

    trace = record(decay, x0, solver="rk4", num_steps=3, probes={"s": probe})
    assert trace.extras["s"].shape == (3, 4)
    assert [i.k for i in seen] == [0, 1, 2]
    np.testing.assert_allclose([i.t for i in seen], trace.ts[:-1])
    np.testing.assert_allclose([i.t_next for i in seen], trace.ts[1:])
    np.testing.assert_allclose(trace.extras["s"], trace.x1_hat.sum(axis=2))


def test_record_dtype_option(x0: np.ndarray) -> None:
    trace = record(decay, x0, num_steps=4, dtype=np.float32)
    assert trace.xs.dtype == np.float32
    assert trace.vs.dtype == np.float32
    full = record(decay, x0, num_steps=4)
    assert full.xs.dtype == np.float64
    np.testing.assert_allclose(trace.xs, full.xs, rtol=1e-6)


def test_record_meta(x0: np.ndarray) -> None:
    trace = record(
        decay,
        x0,
        solver="heun",
        num_steps=6,
        schedule="shifted",
        schedule_kwargs={"shift": 2.0},
        meta={"model": "m", "seed": 3},
    )
    m = trace.meta
    assert m["solver"] == "heun"
    assert m["solver_order"] == 2
    assert m["schedule"] == "shifted"
    assert m["schedule_kwargs"] == {"shift": 2.0}
    assert m["num_steps"] == 6
    assert m["model"] == "m" and m["seed"] == 3
    for key in ("convention", "flowscope_version", "created_unix"):
        assert key in m


def test_record_custom_schedule(x0: np.ndarray) -> None:
    ts = np.array([0.0, 0.1, 0.5, 1.0])
    trace = record(decay, x0, schedule=ts)
    np.testing.assert_array_equal(trace.ts, ts)
    assert trace.meta["schedule"] == "custom"
    with pytest.raises(ValueError, match="does not match"):
        record(decay, x0, schedule=ts, num_steps=5)


def test_record_argument_errors(x0: np.ndarray) -> None:
    with pytest.raises(ValueError, match="num_steps is required"):
        record(decay, x0)
    with pytest.raises(ValueError, match="batch"):
        record(decay, np.ones(3), num_steps=2)
    with pytest.raises(ValueError, match="unknown solver"):
        record(decay, x0, solver="nope", num_steps=2)


def test_record_non_finite_raises(x0: np.ndarray) -> None:
    def blowup(x: np.ndarray, t: float) -> np.ndarray:
        return np.full_like(x, np.inf) if t > 0.3 else x

    with pytest.raises(FloatingPointError, match="non-finite"):
        record(blowup, x0, num_steps=10)


# Derived quantities -----------------------------------------------------------


def test_x1_hat_and_x0_hat(x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, solver="heun", num_steps=5)
    for k in range(trace.num_steps):
        t = trace.ts[k]
        np.testing.assert_allclose(trace.x1_hat[k], trace.xs[k] + (1 - t) * trace.vs[k])
        np.testing.assert_allclose(trace.x0_hat[k], trace.xs[k] - t * trace.vs[k])
    np.testing.assert_allclose(trace.x0_hat[0], trace.xs[0])
    assert trace.initial is trace.xs[0] or np.array_equal(trace.initial, trace.xs[0])
    np.testing.assert_array_equal(trace.final, trace.xs[-1])


def test_x1_hat_exact_on_straight_paths() -> None:
    rng = np.random.default_rng(2)
    noise = rng.standard_normal((5, 2))
    data = rng.standard_normal((5, 2))

    def straight(x: np.ndarray, t: float) -> np.ndarray:
        return data - noise

    trace = record(straight, noise, num_steps=4)
    for k in range(4):
        np.testing.assert_allclose(trace.x1_hat[k], data)
        np.testing.assert_allclose(trace.x0_hat[k], noise)


def test_trace_validation() -> None:
    ts = np.linspace(0, 1, 3)
    xs = np.zeros((3, 2, 1))
    vs = np.zeros((2, 2, 1))
    Trace(ts=ts, xs=xs, vs=vs, nfe=[1, 1])
    with pytest.raises(ValueError):
        Trace(ts=ts, xs=xs[:2], vs=vs, nfe=[1, 1])
    with pytest.raises(ValueError):
        Trace(ts=ts, xs=xs, vs=vs[:1], nfe=[1, 1])
    with pytest.raises(ValueError):
        Trace(ts=ts, xs=xs, vs=vs, nfe=[1])
    with pytest.raises(ValueError):
        Trace(ts=ts, xs=xs, vs=vs, nfe=[1, 1], stage_ts=np.zeros((2, 1)))
    with pytest.raises(ValueError):
        Trace(ts=ts, xs=xs, vs=vs, nfe=[1, 1], extras={"a/b": np.zeros(2)})
    with pytest.raises(ValueError):
        Trace(ts=ts, xs=xs, vs=vs, nfe=[1, 1], extras={"a": np.zeros(3)})


# Trace files ----------------------------------------------------------------


def _assert_same(a: Trace, b: Trace) -> None:
    np.testing.assert_array_equal(a.ts, b.ts)
    np.testing.assert_array_equal(a.xs, b.xs)
    np.testing.assert_array_equal(a.vs, b.vs)
    np.testing.assert_array_equal(a.nfe, b.nfe)
    assert a.xs.dtype == b.xs.dtype
    assert (a.stage_ts is None) == (b.stage_ts is None)
    if a.stage_ts is not None:
        np.testing.assert_array_equal(a.stage_ts, b.stage_ts)
        np.testing.assert_array_equal(a.stage_vs, b.stage_vs)
    assert set(a.extras) == set(b.extras)
    for key in a.extras:
        np.testing.assert_array_equal(a.extras[key], b.extras[key])
    plain = json.loads(json.dumps(a.meta, default=lambda o: np.asarray(o).tolist()))
    assert plain == b.meta


@pytest.fixture
def runs(x0: np.ndarray) -> dict[str, Trace]:
    probe = {"preview": lambda info: info.x1_hat * 2.0}
    return {
        "zeta": record(decay, x0, solver="euler", num_steps=3, meta={"seed": 1}),
        "alpha": record(
            decay,
            x0,
            solver="rk4",
            num_steps=2,
            record_stages=True,
            probes=probe,
            dtype=np.float32,
            meta={"model": "toy", "value_range": [-1, 1], "arr": np.arange(2)},
        ),
    }


def test_save_load_roundtrip(tmp_path, runs: dict[str, Trace]) -> None:
    path = save_traces(tmp_path / "r.fscope", runs)
    assert is_trace_file(path)
    loaded = load_traces(path)
    assert list(loaded) == ["zeta", "alpha"]
    for name in runs:
        _assert_same(runs[name], loaded[name])
    assert loaded["alpha"].meta["arr"] == [0, 1]


def test_uncompressed_and_single_run(tmp_path, runs: dict[str, Trace]) -> None:
    path = save_traces(tmp_path / "u.fscope", runs, compress=False)
    _assert_same(runs["alpha"], load_trace(path, "alpha"))
    with pytest.raises(ValueError, match="pass run="):
        load_trace(path)
    with pytest.raises(KeyError):
        load_trace(path, "missing")
    single = runs["zeta"].save(tmp_path / "s.fscope")
    _assert_same(runs["zeta"], Trace.load(single))
    assert list(load_traces(single)) == ["main"]


def test_read_manifest(tmp_path, runs: dict[str, Trace]) -> None:
    path = save_traces(tmp_path / "m.fscope", runs)
    manifest = read_manifest(path)
    assert manifest["format"] == "flowscope-trace"
    assert manifest["version"] == FORMAT_VERSION
    alpha = manifest["runs"]["alpha"]
    assert alpha["num_steps"] == 2
    assert alpha["batch_size"] == 4
    assert alpha["sample_shape"] == [3]
    assert alpha["total_nfe"] == 8
    assert alpha["dtype"] == "float32"
    assert alpha["has_stages"] is True
    assert alpha["extras"] == {"preview": [2, 4, 3]}
    assert alpha["meta"]["model"] == "toy"
    assert list(manifest["runs"]) == ["zeta", "alpha"]


def test_bytes_roundtrip(runs: dict[str, Trace]) -> None:
    blob = to_bytes(runs)
    assert blob[:2] == b"PK"
    loaded = from_bytes(blob)
    for name in runs:
        _assert_same(runs[name], loaded[name])
    raw = to_bytes(runs, compress=False)
    assert len(raw) > len(blob)
    _assert_same(runs["zeta"], from_bytes(raw)["zeta"])


def test_save_rejects_bad_names(tmp_path, runs: dict[str, Trace]) -> None:
    for bad in ("", "a/b", "manifest.json"):
        with pytest.raises(ValueError, match="invalid run name"):
            save_traces(tmp_path / "x.fscope", {bad: runs["zeta"]})
    with pytest.raises(ValueError, match="nothing to save"):
        save_traces(tmp_path / "x.fscope", {})


def test_save_rejects_unserializable_meta(tmp_path, runs: dict[str, Trace]) -> None:
    runs["zeta"].meta["bad"] = object()
    with pytest.raises(TypeError):
        save_traces(tmp_path / "x.fscope", runs)


def _npz_with_manifest(manifest: dict) -> bytes:
    buf = io.BytesIO()
    data = json.dumps(manifest).encode("utf-8")
    np.savez(buf, **{"manifest.json": np.frombuffer(data, dtype=np.uint8)})
    return buf.getvalue()


def test_reject_bad_files(tmp_path) -> None:
    plain = tmp_path / "plain.npz"
    np.savez(plain, a=np.zeros(3))
    with pytest.raises(ValueError, match="manifest missing"):
        load_traces(plain)
    assert not is_trace_file(plain)

    with pytest.raises(ValueError, match="wrong format"):
        from_bytes(_npz_with_manifest({"format": "other", "version": 1, "runs": {}}))

    with pytest.raises(ValueError, match="newer"):
        from_bytes(
            _npz_with_manifest(
                {"format": "flowscope-trace", "version": FORMAT_VERSION + 1, "runs": {}}
            )
        )

    junk = tmp_path / "junk.fscope"
    junk.write_bytes(b"not a zip file")
    assert not is_trace_file(junk)
    assert not is_trace_file(tmp_path / "missing.fscope")


def test_load_never_unpickles(tmp_path) -> None:
    path = tmp_path / "pickled.fscope"
    manifest = json.dumps(
        {"format": "flowscope-trace", "version": 1, "runs": {"r": {}}}
    ).encode()
    with zipfile.ZipFile(path, "w") as zf:
        buf = io.BytesIO()
        np.save(buf, np.frombuffer(manifest, dtype=np.uint8))
        zf.writestr("manifest.json.npy", buf.getvalue())
        buf = io.BytesIO()
        np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        zf.writestr("r/ts.npy", buf.getvalue())
    with pytest.raises(ValueError):
        load_traces(path)


# Resume and branch ----------------------------------------------------------


@pytest.mark.parametrize("name", list(SOLVERS))
def test_resume_step_zero_reproduces(name: str, x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, solver=name, num_steps=6, record_stages=True)
    again = resume(linear_flow, trace, 0)
    np.testing.assert_array_equal(again.xs, trace.xs)
    np.testing.assert_array_equal(again.vs, trace.vs)
    np.testing.assert_array_equal(again.nfe, trace.nfe)
    np.testing.assert_array_equal(again.stage_vs, trace.stage_vs)
    assert again.meta["branched_from_step"] == 0
    assert again.meta["edited"] is False


@pytest.mark.parametrize("k", [1, 3, 5])
def test_resume_from_middle_without_edit_matches(k: int, x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, solver="heun", num_steps=6)
    again = resume(linear_flow, trace, k)
    np.testing.assert_allclose(again.xs, trace.xs, atol=1e-12)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_branch_keeps_head(k: int, x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, solver="rk4", num_steps=6, record_stages=True)
    delta = np.full_like(x0, 0.3)
    out = branch(linear_flow, trace, k, delta)
    np.testing.assert_array_equal(out.xs[:k], trace.xs[:k])
    np.testing.assert_array_equal(out.vs[:k], trace.vs[:k])
    np.testing.assert_allclose(out.xs[k], trace.xs[k] + delta)
    assert not np.allclose(out.xs[-1], trace.xs[-1])
    assert out.xs.shape == trace.xs.shape
    assert out.stage_vs.shape == trace.stage_vs.shape
    assert out.meta["branched_from_step"] == k
    assert out.meta["edited"] is True
    np.testing.assert_array_equal(
        trace.xs[k], record(linear_flow, x0, solver="rk4", num_steps=6).xs[k]
    )


def test_branch_tail_matches_fresh_run(x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, solver="heun", num_steps=6)
    k = 2
    delta = np.random.default_rng(5).standard_normal(x0.shape)
    out = branch(linear_flow, trace, k, delta)
    tail = record(
        linear_flow, trace.xs[k] + delta, solver="heun", schedule=trace.ts[k:]
    )
    np.testing.assert_allclose(out.xs[k:], tail.xs)


def test_resume_at_last_step(x0: np.ndarray) -> None:
    trace = record(decay, x0, num_steps=4)
    new_final = np.zeros_like(x0)
    out = resume(decay, trace, 4, new_final)
    np.testing.assert_array_equal(out.xs[:4], trace.xs[:4])
    np.testing.assert_array_equal(out.xs[4], new_final)
    np.testing.assert_array_equal(out.vs, trace.vs)
    np.testing.assert_array_equal(trace.xs[4], record(decay, x0, num_steps=4).xs[4])


def test_resume_solver_switch(x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, solver="euler", num_steps=6)
    out = resume(linear_flow, trace, 3, solver="rk4")
    np.testing.assert_array_equal(out.nfe, [1, 1, 1, 4, 4, 4])
    np.testing.assert_array_equal(out.xs[:4], trace.xs[:4])
    assert out.meta["solver"] == "rk4"
    assert not np.allclose(out.xs[-1], trace.xs[-1])


def test_resume_errors(x0: np.ndarray) -> None:
    trace = record(decay, x0, num_steps=4)
    with pytest.raises(ValueError, match="step"):
        resume(decay, trace, 5)
    with pytest.raises(ValueError, match="step"):
        resume(decay, trace, -1)
    with pytest.raises(ValueError, match="shape"):
        resume(decay, trace, 1, np.zeros((2, 3)))


def test_resume_keeps_dtype(x0: np.ndarray) -> None:
    trace = record(linear_flow, x0, num_steps=4, dtype=np.float32)
    out = branch(linear_flow, trace, 2, np.ones(x0.shape))
    assert out.xs.dtype == np.float32
    assert out.vs.dtype == np.float32
