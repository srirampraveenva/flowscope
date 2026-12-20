"""Local HTTP server for the flowscope viewer and live re-sampling.

The server holds a Session: an ordered set of named runs and, optionally, the
models those runs came from. With a model attached it can record new runs,
branch a run by editing its state at one step, and re-run a run's starting
noise with other solver settings. It can also measure a run's sensitivity
to perturbations and evaluate a 2-D model's velocity field on a grid. The
HTTP API is described in docs/server-api.md. Trajectories travel as .fscope
bytes, everything else as JSON.

Only the standard library is used, so the server works anywhere flowscope
is installed. It is meant for a single user on localhost.
"""

from __future__ import annotations

import json
import math
import mimetypes
import threading
import webbrowser
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np

from . import __version__
from .diagnostics import sensitivity
from .models import LiveModel, load_model
from .recorder import record, resume
from .schedules import SCHEDULES, get_schedule
from .solvers import SOLVERS
from .trace import Trace, to_bytes

__all__ = [
    "LiveModel",
    "Session",
    "ApiError",
    "record_model_run",
    "toy_module",
    "make_server",
    "serve",
    "VIEWER_DIR",
    "MAX_BODY_BYTES",
    "MAX_STEPS",
    "MAX_BATCH",
    "MAX_SENSITIVITY_STEPS",
    "MAX_SENSITIVITY_WORK",
    "MAX_FIELD_GRID",
]

VIEWER_DIR = Path(__file__).resolve().parent / "_viewer"
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_STEPS = 1000
MAX_BATCH = 256
MAX_COMPARE_CONFIGS = 16
# Sensitivity re-runs the tail of a run once per chosen step. Work counts
# velocity evaluations times batch size times sample size.
MAX_SENSITIVITY_STEPS = 50
MAX_SENSITIVITY_WORK = 200_000_000
MAX_FIELD_GRID = 64
DEFAULT_FIELD_GRID = 24
STORE_DTYPE = np.float32

DEFAULT_SOLVER = "heun"
DEFAULT_STEPS = 20
DEFAULT_BATCH = 8
DEFAULT_REFERENCE = {"solver": "rk4", "num_steps": 100}


class ApiError(Exception):
    """An error that maps to an HTTP status and a JSON message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message


def toy_module() -> ModuleType | None:
    """Return flowscope.toy if it is installed and usable, else None."""
    try:
        from . import toy
    except ImportError:
        return None
    if not (hasattr(toy, "get_model") and hasattr(toy, "list_models")):
        return None
    return toy


def _toy_model(name: str) -> LiveModel | None:
    toy = toy_module()
    if toy is None:
        return None
    try:
        if name not in toy.list_models():
            return None
        return toy.get_model(name)
    except (KeyError, ValueError):
        return None


def record_model_run(
    model: LiveModel,
    *,
    solver: str,
    num_steps: int,
    schedule: str = "uniform",
    schedule_kwargs: Mapping[str, float] | None = None,
    seed: int = 0,
    batch_size: int = DEFAULT_BATCH,
    x0: np.ndarray | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Trace:
    """Record one run of a model and store it as float32.

    The starting noise is rounded to float32 before integration, which
    always runs in float64. A later re-run that starts from the stored
    xs[0] therefore sees exactly the same starting point.
    """
    if x0 is None:
        x0 = np.asarray(model.sample_noise(batch_size, seed))
    start = np.asarray(x0, dtype=STORE_DTYPE).astype(np.float64)
    run_meta: dict[str, Any] = dict(model.meta)
    run_meta.update({"model": model.name, "seed": int(seed)})
    if meta:
        run_meta.update(meta)
    return record(
        model.velocity,
        start,
        solver=solver,
        num_steps=num_steps,
        schedule=schedule,
        schedule_kwargs=dict(schedule_kwargs or {}),
        dtype=STORE_DTYPE,
        meta=run_meta,
    )


# Input validation -----------------------------------------------------------


def _get_int(
    body: Mapping[str, Any], key: str, default: int | None, lo: int, hi: int
) -> int:
    value = body.get(key, default)
    if value is None:
        raise ApiError(400, f"{key} is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(400, f"{key} must be an integer")
    if isinstance(value, float) and not value.is_integer():
        raise ApiError(400, f"{key} must be an integer")
    value = int(value)
    if not lo <= value <= hi:
        raise ApiError(400, f"{key} must be between {lo} and {hi}")
    return value


def _get_number(body: Mapping[str, Any], key: str, default: float | None) -> float:
    value = body.get(key, default)
    if value is None:
        raise ApiError(400, f"{key} is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(400, f"{key} must be a number")
    if not math.isfinite(value):
        raise ApiError(400, f"{key} must be finite")
    return float(value)


def _get_str(body: Mapping[str, Any], key: str, default: str | None) -> str | None:
    value = body.get(key, default)
    if value is not None and not isinstance(value, str):
        raise ApiError(400, f"{key} must be a string")
    return value


def _get_object(body: Any, what: str) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ApiError(400, f"{what} must be a JSON object")
    return body


def _check_solver(name: str | None) -> str:
    if name not in SOLVERS:
        raise ApiError(400, f"unknown solver {name!r}, expected one of {list(SOLVERS)}")
    return name


def _check_schedule(name: str | None) -> str:
    if name not in SCHEDULES:
        raise ApiError(
            400, f"unknown schedule {name!r}, expected one of {list(SCHEDULES)}"
        )
    return name


def _check_schedule_kwargs(value: Any) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ApiError(400, "schedule_kwargs must be a JSON object")
    out: dict[str, float] = {}
    for key in value:
        out[str(key)] = _get_number(value, key, None)
    return out


def _check_schedule_call(
    schedule: str, num_steps: int, kwargs: Mapping[str, float]
) -> None:
    try:
        get_schedule(schedule, num_steps, **kwargs)
    except (TypeError, ValueError) as exc:
        raise ApiError(400, f"invalid schedule settings: {exc}") from None


def _check_name(name: str) -> str:
    if not name or "/" in name or name == "manifest.json" or len(name) > 200:
        raise ApiError(400, f"invalid run name {name!r}")
    return name


def _float_list(value: Any, key: str, size: int) -> np.ndarray:
    if not isinstance(value, list):
        raise ApiError(400, f"{key} must be a list of numbers")
    if len(value) != size:
        raise ApiError(400, f"{key} must hold {size} numbers, got {len(value)}")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        raise ApiError(400, f"{key} must be a list of numbers")
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ApiError(400, f"{key} must hold finite numbers")
    return arr


def _with_dtype(trace: Trace, dtype: Any) -> Trace:
    return Trace(
        ts=trace.ts,
        xs=trace.xs.astype(dtype),
        vs=trace.vs.astype(dtype),
        nfe=trace.nfe,
        meta=dict(trace.meta),
        stage_ts=trace.stage_ts,
        stage_vs=None if trace.stage_vs is None else trace.stage_vs.astype(dtype),
        extras=dict(trace.extras),
    )


def apply_edit(x: np.ndarray, edit: Mapping[str, Any]) -> np.ndarray:
    """Apply a branch edit (see docs/server-api.md) to a state of shape (B, *D)."""
    edit = _get_object(edit, "edit")
    kind = edit.get("kind")
    batch = x.shape[0]
    sample_size = int(np.prod(x.shape[1:], dtype=np.int64))

    if kind == "noise":
        scale = _get_number(edit, "scale", None)
        seed = _get_int(edit, "seed", 0, 0, 2**63 - 1)
        rng = np.random.default_rng(seed)
        with np.errstate(over="ignore", invalid="ignore"):
            target = x + scale * rng.standard_normal(x.shape)
    elif kind == "scale":
        scale = _get_number(edit, "scale", None)
        with np.errstate(over="ignore", invalid="ignore"):
            target = x * scale
    elif kind == "set":
        values = _float_list(edit.get("values"), "values", batch * sample_size)
        target = values.reshape(x.shape)
    else:
        raise ApiError(400, f"unknown edit kind {kind!r}, expected noise, scale or set")

    mask = edit.get("mask")
    if mask is not None:
        m = _float_list(mask, "mask", sample_size)
        if np.any(m < 0) or np.any(m > 1):
            raise ApiError(400, "mask values must lie in [0, 1]")
        m = m.reshape(x.shape[1:])
        target = x + m * (target - x)

    samples = edit.get("samples")
    if samples is not None:
        if not isinstance(samples, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in samples
        ):
            raise ApiError(400, "samples must be a list of integers")
        if any(not 0 <= i < batch for i in samples):
            raise ApiError(400, f"samples must be batch indices in [0, {batch - 1}]")
        keep = np.ones(batch, dtype=bool)
        keep[samples] = False
        target = np.where(keep.reshape((-1,) + (1,) * (x.ndim - 1)), x, target)

    if not np.all(np.isfinite(target)):
        raise ApiError(400, "the edit produced non-finite values")
    return np.asarray(target, dtype=np.float64)


def _edit_summary(edit: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": edit.get("kind")}
    for key in ("scale", "seed"):
        if key in edit:
            out[key] = edit[key]
    out["masked"] = edit.get("mask") is not None
    if edit.get("samples") is not None:
        out["samples"] = list(edit["samples"])
    return out


# Session --------------------------------------------------------------------


class Session:
    """Runs and models held by a server, with the logic behind every endpoint.

    All methods that take a request body accept the parsed JSON and raise
    ApiError for bad input, so they can be tested without HTTP.
    """

    def __init__(
        self,
        runs: Mapping[str, Trace] | None = None,
        models: Iterable[LiveModel] | None = None,
    ) -> None:
        self.runs: OrderedDict[str, Trace] = OrderedDict()
        self.models: dict[str, LiveModel] = {}
        self._lock = threading.Lock()
        for name, trace in (runs or {}).items():
            self.add_run(name, trace)
        for model in models or ():
            self.add_model(model)

    # Bookkeeping -------------------------------------------------------------

    @property
    def live(self) -> bool:
        return bool(self.models)

    def add_model(self, model: LiveModel) -> None:
        self.models[model.name] = model

    def add_run(self, name: str, trace: Trace) -> str:
        """Store a run under name, or name-2, name-3 and so on if taken."""
        _check_name(name)
        with self._lock:
            unique = self._unique(name, self.runs)
            self.runs[unique] = trace
        return unique

    @staticmethod
    def _unique(name: str, taken: Mapping[str, Any]) -> str:
        if name not in taken:
            return name
        i = 2
        while f"{name}-{i}" in taken:
            i += 1
        return f"{name}-{i}"

    def attach_models_from_meta(self) -> list[str]:
        """Attach toy models named in the meta of held runs. Returns new names."""
        added = []
        for trace in list(self.runs.values()):
            name = trace.meta.get("model")
            if isinstance(name, str) and name not in self.models:
                model = _toy_model(name)
                if model is not None:
                    self.add_model(model)
                    added.append(name)
        return added

    def get_run(self, name: Any) -> Trace:
        if not isinstance(name, str):
            raise ApiError(400, "run must be a string")
        try:
            return self.runs[name]
        except KeyError:
            raise ApiError(404, f"unknown run {name!r}") from None

    def _model_for_run(self, run: str, trace: Trace) -> LiveModel:
        if not self.live:
            raise ApiError(
                409,
                "the server has no model, start it with --model NAME or --model module:attribute",
            )
        name = trace.meta.get("model")
        if not isinstance(name, str):
            raise ApiError(409, f"run {run!r} was not recorded from a model")
        model = self.models.get(name)
        if model is None:
            raise ApiError(409, f"model {name!r} of run {run!r} is not loaded")
        return model

    # Endpoints ---------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "live": self.live,
            "models": list(self.models),
            "solvers": list(SOLVERS),
            "schedules": list(SCHEDULES),
            "runs": list(self.runs),
        }

    def all_runs(self) -> dict[str, Trace]:
        with self._lock:
            return dict(self.runs)

    def record_run(self, body: Any) -> dict[str, Trace]:
        """POST /api/record. Returns {name: trace} for the new run."""
        body = _get_object(body, "request body")
        model = self._model_by_name(_get_str(body, "model", None))

        solver = _check_solver(_get_str(body, "solver", DEFAULT_SOLVER))
        num_steps = _get_int(body, "num_steps", DEFAULT_STEPS, 1, MAX_STEPS)
        schedule = _check_schedule(_get_str(body, "schedule", "uniform"))
        schedule_kwargs = _check_schedule_kwargs(body.get("schedule_kwargs"))
        seed = _get_int(body, "seed", 0, 0, 2**32 - 1)
        batch_size = _get_int(body, "batch_size", DEFAULT_BATCH, 1, MAX_BATCH)
        _check_schedule_call(schedule, num_steps, schedule_kwargs)
        name = _get_str(body, "name", None) or f"{solver}-{num_steps}"
        _check_name(name)

        trace = _run(
            lambda: record_model_run(
                model,
                solver=solver,
                num_steps=num_steps,
                schedule=schedule,
                schedule_kwargs=schedule_kwargs,
                seed=seed,
                batch_size=batch_size,
            )
        )
        name = self.add_run(name, trace)
        return {name: trace}

    def branch_run(self, body: Any) -> dict[str, Trace]:
        """POST /api/branch. Returns {name: trace} for the branched run."""
        body = _get_object(body, "request body")
        run = body.get("run")
        parent = self.get_run(run)
        model = self._model_for_run(run, parent)
        step = _get_int(body, "step", None, 0, parent.num_steps)
        edit = _get_object(body.get("edit"), "edit")
        name = _get_str(body, "name", None) or f"{run}@{step}"
        _check_name(name)

        work = _with_dtype(parent, np.float64)
        x = apply_edit(work.xs[step], edit)

        def go() -> Trace:
            out = resume(model.velocity, work, step, x)
            out.meta.update(
                {
                    "branched_from_step": step,
                    "parent": run,
                    "edit": _edit_summary(edit),
                    "model": model.name,
                }
            )
            return _with_dtype(out, STORE_DTYPE)

        trace = _run(go)
        name = self.add_run(name, trace)
        return {name: trace}

    def compare_run(self, body: Any) -> dict[str, Trace]:
        """POST /api/compare. Returns the original, the config runs and the reference.

        The config runs and the reference are kept in the session under unique
        names, so they can be branched like any other run.
        """
        body = _get_object(body, "request body")
        run = body.get("run")
        original = self.get_run(run)
        model = self._model_for_run(run, original)

        configs = body.get("configs", [])
        if not isinstance(configs, list):
            raise ApiError(400, "configs must be a list")
        if len(configs) > MAX_COMPARE_CONFIGS:
            raise ApiError(400, f"at most {MAX_COMPARE_CONFIGS} configs")
        reference = body.get("reference", DEFAULT_REFERENCE)

        base_schedule = original.meta.get("schedule")
        if base_schedule not in SCHEDULES:
            base_schedule = "uniform"
        base_kwargs = original.meta.get("schedule_kwargs") or {}

        def parse(cfg: Any, what: str, default_schedule: str) -> dict[str, Any]:
            cfg = _get_object(cfg, what)
            schedule = _check_schedule(_get_str(cfg, "schedule", default_schedule))
            if "schedule_kwargs" in cfg:
                kwargs = _check_schedule_kwargs(cfg["schedule_kwargs"])
            elif schedule == base_schedule and default_schedule == base_schedule:
                kwargs = _check_schedule_kwargs(base_kwargs)
            else:
                kwargs = {}
            plan = {
                "solver": _check_solver(_get_str(cfg, "solver", None)),
                "num_steps": _get_int(cfg, "num_steps", None, 1, MAX_STEPS),
                "schedule": schedule,
                "schedule_kwargs": kwargs,
            }
            _check_schedule_call(schedule, plan["num_steps"], kwargs)
            return plan

        plans = [(None, parse(c, "config", base_schedule)) for c in configs]
        if reference is not None:
            plans.append(("reference", parse(reference, "reference", "uniform")))

        x0 = original.xs[0]
        has_seed = "seed" in original.meta
        results: list[tuple[str, Trace]] = []
        for fixed_name, plan in plans:
            meta: dict[str, Any] = {"compare_group": run}
            if has_seed:
                meta["seed"] = original.meta["seed"]
            trace = _run(
                lambda plan=plan, meta=meta: record_model_run(
                    model, x0=x0, meta=meta, **plan
                )
            )
            if not has_seed:
                trace.meta.pop("seed", None)
            name = fixed_name or f"{plan['solver']}-{plan['num_steps']}"
            results.append((name, trace))

        # Store only once every run has finished, so a failed config keeps none.
        out: dict[str, Trace] = {run: original}
        for name, trace in results:
            out[self.add_run(name, trace)] = trace
        return out

    def sensitivity_run(self, body: Any) -> dict[str, Any]:
        """POST /api/sensitivity. Returns per-step sensitivity of a run as JSON."""
        body = _get_object(body, "request body")
        run = body.get("run")
        trace = self.get_run(run)
        model = self._model_for_run(run, trace)
        scale = _get_number(body, "scale", 0.05)
        if scale <= 0:
            raise ApiError(400, "scale must be positive")
        seed = _get_int(body, "seed", 0, 0, 2**32 - 1)
        s = trace.num_steps
        steps_value = body.get("steps")
        if steps_value is None:
            steps = _spread(s, MAX_SENSITIVITY_STEPS)
        else:
            if not isinstance(steps_value, list) or not all(
                isinstance(k, int) and not isinstance(k, bool) for k in steps_value
            ):
                raise ApiError(400, "steps must be a list of integers or null")
            if not steps_value:
                raise ApiError(400, "steps must not be empty")
            if len(steps_value) > MAX_SENSITIVITY_STEPS:
                raise ApiError(400, f"at most {MAX_SENSITIVITY_STEPS} steps")
            if any(not 0 <= k < s for k in steps_value):
                raise ApiError(400, f"steps must lie in [0, {s - 1}]")
            steps = sorted(set(steps_value))

        tail_nfe = np.cumsum(trace.nfe[::-1])[::-1]
        per_eval = trace.batch_size * int(np.prod(trace.sample_shape, dtype=np.int64))
        work = int(sum(int(tail_nfe[k]) for k in steps)) * per_eval
        if work > MAX_SENSITIVITY_WORK:
            raise ApiError(
                400,
                f"sensitivity of run {run!r} needs about {work:.3g} element "
                f"evaluations, the limit is {MAX_SENSITIVITY_WORK:.3g}, pass fewer steps",
            )

        work_trace = _with_dtype(trace, np.float64)
        try:
            values = sensitivity(model.velocity, work_trace, scale, seed, steps)
        except FloatingPointError as exc:
            raise ApiError(400, f"sampling diverged: {exc}") from None
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
        return {
            "run": run,
            "t": [float(trace.ts[k]) for k in steps],
            "steps": steps,
            "mean": [_clean(v) for v in values.mean(axis=1)],
            "per_sample": [[_clean(v) for v in row] for row in values],
        }

    def velocity_field(self, body: Any) -> dict[str, Any]:
        """POST /api/field. Evaluates a 2-D model's velocity on a regular grid."""
        body = _get_object(body, "request body")
        model = self._model_by_name(_get_str(body, "model", None))
        if tuple(model.sample_shape) != (2,):
            raise ApiError(
                400,
                f"model {model.name!r} has sample shape {list(model.sample_shape)}, "
                "the field needs [2]",
            )
        t = _get_number(body, "t", None)
        if not 0.0 <= t <= 1.0:
            raise ApiError(400, "t must lie in [0, 1]")
        bounds = body.get("bounds")
        if not isinstance(bounds, list) or len(bounds) != 4:
            raise ApiError(400, "bounds must be [xmin, xmax, ymin, ymax]")
        xmin, xmax, ymin, ymax = (
            _get_number({"bounds": b}, "bounds", None) for b in bounds
        )
        if not (xmin < xmax and ymin < ymax):
            raise ApiError(400, "bounds must have xmin < xmax and ymin < ymax")
        grid = _get_int(body, "grid", DEFAULT_FIELD_GRID, 2, MAX_FIELD_GRID)

        gx, gy = np.meshgrid(
            np.linspace(xmin, xmax, grid), np.linspace(ymin, ymax, grid)
        )
        points = np.stack([gx.ravel(), gy.ravel()], axis=1)
        try:
            v = np.asarray(model.velocity(points, t), dtype=np.float64)
        except FloatingPointError as exc:
            raise ApiError(400, f"velocity diverged: {exc}") from None
        if v.shape != points.shape:
            raise ApiError(
                500,
                f"velocity returned shape {list(v.shape)}, expected {list(points.shape)}",
            )
        u = v[:, 0].reshape(grid, grid)
        w = v[:, 1].reshape(grid, grid)
        return {
            "t": t,
            "bounds": [xmin, xmax, ymin, ymax],
            "grid": grid,
            "u": [[_clean(a) for a in row] for row in u],
            "v": [[_clean(a) for a in row] for row in w],
        }

    def _model_by_name(self, name: str | None) -> LiveModel:
        if not self.live:
            raise ApiError(
                409,
                "the server has no model, start it with --model NAME or --model module:attribute",
            )
        if name is None:
            if len(self.models) != 1:
                raise ApiError(400, f"model is required, one of {list(self.models)}")
            name = next(iter(self.models))
        model = self.models.get(name)
        if model is None:
            raise ApiError(404, f"unknown model {name!r}")
        return model


def _clean(x: Any) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _spread(n: int, limit: int) -> list[int]:
    """Up to limit indices in [0, n), evenly spread and always including 0 and n - 1."""
    if n <= limit:
        return list(range(n))
    idx = np.unique(np.linspace(0, n - 1, limit).round().astype(int))
    return [int(i) for i in idx]


def _run(fn: Any) -> Trace:
    try:
        return fn()
    except FloatingPointError as exc:
        raise ApiError(400, f"sampling diverged: {exc}") from None
    except ValueError as exc:
        raise ApiError(400, str(exc)) from None


# HTTP -----------------------------------------------------------------------

_EXTRA_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
    ".fscope": "application/octet-stream",
}

_MISSING_VIEWER_PAGE = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>flowscope</title>
<style>body{font-family:system-ui,sans-serif;max-width:40em;margin:4em auto;
line-height:1.5;padding:0 1em}code,pre{background:#f2f2f2;padding:.1em .3em}
pre{padding:.8em}</style></head>
<body>
<h1>flowscope</h1>
<p>The server is running, but the viewer has not been built into this
installation.</p>
<p>Build it from a checkout of the repository:</p>
<pre>cd viewer &amp;&amp; npm install &amp;&amp; npm run build</pre>
<p>The build writes to <code>src/flowscope/_viewer</code>. Restart
<code>flowscope serve</code> afterwards. The API is already available under
<a href="/api/health">/api/health</a>.</p>
</body>
</html>
"""


def _content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _EXTRA_TYPES:
        return _EXTRA_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], session: Session, viewer_dir: Path
    ) -> None:
        self.session = session
        self.viewer_dir = viewer_dir
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = f"flowscope/{__version__}"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    # Responses ---------------------------------------------------------------

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send(status, body, "application/json", {"Cache-Control": "no-store"})

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _traces(self, runs: Mapping[str, Trace]) -> None:
        self._send(
            200,
            to_bytes(runs),
            "application/octet-stream",
            {"Cache-Control": "no-store"},
        )

    # Dispatch ----------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        path = urlsplit(self.path).path
        try:
            if path == "/api" or path.startswith("/api/"):
                self._api(method, path)
            elif method == "GET":
                self._static(path)
            else:
                raise ApiError(405, f"method {method} not allowed on {path}")
        except ApiError as exc:
            if method == "POST":
                self.close_connection = True
            self._error(exc.status, exc.message)
        except Exception as exc:  # noqa: BLE001
            self.close_connection = True
            self._error(500, f"internal error: {type(exc).__name__}: {exc}")

    def _api(self, method: str, path: str) -> None:
        session = self.server.session
        gets = {"/api/health", "/api/trace"}
        posts = {
            "/api/record": session.record_run,
            "/api/branch": session.branch_run,
            "/api/compare": session.compare_run,
        }
        json_posts = {
            "/api/sensitivity": session.sensitivity_run,
            "/api/field": session.velocity_field,
        }
        if path not in gets and path not in posts and path not in json_posts:
            raise ApiError(404, f"unknown endpoint {path}")
        if (method == "GET") != (path in gets):
            raise ApiError(405, f"method {method} not allowed on {path}")
        if path == "/api/health":
            self._json(200, session.health())
        elif path == "/api/trace":
            runs = session.all_runs()
            if not runs:
                raise ApiError(404, "the server holds no runs")
            self._traces(runs)
        elif path in json_posts:
            self._json(200, json_posts[path](self._read_json()))
        else:
            self._traces(posts[path](self._read_json()))

    def _read_json(self) -> Any:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ApiError(400, "Content-Length is required")
        try:
            length = int(length_header)
        except ValueError:
            raise ApiError(400, "invalid Content-Length") from None
        if length < 0:
            raise ApiError(400, "invalid Content-Length")
        if length > MAX_BODY_BYTES:
            raise ApiError(413, f"request body larger than {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, f"invalid JSON: {exc}") from None

    def _static(self, path: str) -> None:
        root = self.server.viewer_dir
        index = root / "index.html"
        if not index.is_file():
            if path in ("/", "/index.html"):
                self._send(
                    200,
                    _MISSING_VIEWER_PAGE.encode("utf-8"),
                    "text/html; charset=utf-8",
                    {"Cache-Control": "no-store"},
                )
                return
            raise ApiError(404, f"not found: {path}")

        rel = unquote(path).lstrip("/")
        if "\x00" in rel or "\\" in rel:
            raise ApiError(404, f"not found: {path}")
        target = index if rel in ("", "index.html") else (root / rel)
        try:
            resolved = target.resolve()
            resolved.relative_to(root.resolve())
        except (ValueError, OSError):
            raise ApiError(404, f"not found: {path}") from None
        if not resolved.is_file():
            raise ApiError(404, f"not found: {path}")
        cache = "no-cache" if resolved.name == "index.html" else "public, max-age=3600"
        self._send(
            200,
            resolved.read_bytes(),
            _content_type(resolved),
            {"Cache-Control": cache},
        )


def make_server(
    session: Session,
    host: str = "127.0.0.1",
    port: int = 8765,
    viewer_dir: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create (but do not start) a server for session. Port 0 picks a free port."""
    root = Path(viewer_dir) if viewer_dir is not None else VIEWER_DIR
    return _Server((host, port), session, root)


def _resolve_models(models: Iterable[LiveModel | str] | None) -> list[LiveModel]:
    """Turn toy names and module:attribute specs into models."""
    return [load_model(m) if isinstance(m, str) else m for m in models or ()]


def serve(
    traces: Mapping[str, Trace] | None = None,
    models: Iterable[LiveModel | str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Serve the viewer and the API until interrupted.

    models may hold model objects or toy model names. Toy models named in
    the meta of the given traces are attached as well, so live editing works
    on runs that came from a toy model.
    """
    session = Session(runs=traces, models=_resolve_models(models))
    session.attach_models_from_meta()
    server = make_server(session, host, port)
    bound_host, bound_port = server.server_address[:2]
    shown_host = "127.0.0.1" if bound_host in ("0.0.0.0", "") else bound_host
    url = f"http://{shown_host}:{bound_port}/"
    print(f"flowscope {__version__} serving at {url}")
    print(f"  runs: {', '.join(session.runs) or 'none'}")
    print(f"  models: {', '.join(session.models) or 'none (view only)'}")
    if not (VIEWER_DIR / "index.html").is_file():
        print("  viewer not built, run: cd viewer && npm install && npm run build")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
