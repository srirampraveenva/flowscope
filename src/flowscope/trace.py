"""The trace: a recorded sampling trajectory, and its on-disk format.

A Trace holds one sampling run of S solver steps over a batch of B samples
with per-sample shape D:

    ts       (S + 1,)            times, ts[0] = start, ts[-1] = end
    xs       (S + 1, B, *D)      states, xs[k] is the state at ts[k]
    vs       (S, B, *D)          velocity at (xs[k], ts[k]), the first
                                 evaluation of step k
    nfe      (S,)                velocity evaluations used by step k
    stage_ts (S, K)              optional, times of every solver stage
    stage_vs (S, K, B, *D)       optional, velocity at every solver stage
    extras   name -> (S, ...)    optional per-step arrays from probes,
                                 for example decoded previews or activations

Files use the .fscope extension. A file is a numpy .npz archive that holds
one or more named runs plus a JSON manifest, so a cluster job can write
several solver settings for the same starting noise into one file. Arrays are
stored under "<run>/<field>" and the manifest under "manifest.json" as UTF-8
bytes. Loading never unpickles.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "Trace",
    "to_bytes",
    "from_bytes",
    "is_trace_file",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "save_traces",
    "load_traces",
    "load_trace",
    "read_manifest",
]

FORMAT_NAME = "flowscope-trace"
FORMAT_VERSION = 1
_MANIFEST_KEY = "manifest.json"
_SEP = "/"


@dataclass
class Trace:
    ts: np.ndarray
    xs: np.ndarray
    vs: np.ndarray
    nfe: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    stage_ts: np.ndarray | None = None
    stage_vs: np.ndarray | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.ts = np.asarray(self.ts, dtype=np.float64)
        self.xs = np.asarray(self.xs)
        self.vs = np.asarray(self.vs)
        self.nfe = np.asarray(self.nfe, dtype=np.int64)
        self.validate()

    # Shapes ---------------------------------------------------------------

    @property
    def num_steps(self) -> int:
        return int(self.ts.shape[0] - 1)

    @property
    def batch_size(self) -> int:
        return int(self.xs.shape[1])

    @property
    def sample_shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.xs.shape[2:])

    @property
    def total_nfe(self) -> int:
        return int(self.nfe.sum())

    def validate(self) -> None:
        s = self.ts.shape[0] - 1
        if self.ts.ndim != 1 or s < 1:
            raise ValueError("ts must be 1-D with at least two entries")
        if self.xs.ndim < 2 or self.xs.shape[0] != s + 1:
            raise ValueError(f"xs must have shape (S+1, B, ...), got {self.xs.shape}")
        if self.vs.shape != (s,) + self.xs.shape[1:]:
            raise ValueError(
                f"vs must have shape {(s,) + self.xs.shape[1:]}, got {self.vs.shape}"
            )
        if self.nfe.shape != (s,):
            raise ValueError(f"nfe must have shape ({s},), got {self.nfe.shape}")
        if (self.stage_ts is None) != (self.stage_vs is None):
            raise ValueError("stage_ts and stage_vs must be given together")
        if self.stage_ts is not None:
            self.stage_ts = np.asarray(self.stage_ts, dtype=np.float64)
            self.stage_vs = np.asarray(self.stage_vs)
            if self.stage_ts.ndim != 2 or self.stage_ts.shape[0] != s:
                raise ValueError("stage_ts must have shape (S, K)")
            k = self.stage_ts.shape[1]
            if self.stage_vs.shape != (s, k) + self.xs.shape[1:]:
                raise ValueError("stage_vs must have shape (S, K, B, ...)")
        for name, arr in self.extras.items():
            if _SEP in name or not name:
                raise ValueError(f"invalid extra name {name!r}")
            if np.asarray(arr).shape[:1] != (s,):
                raise ValueError(f"extra {name!r} must have leading dimension {s}")

    # Derived quantities ----------------------------------------------------

    def _t_col(self, ts: np.ndarray) -> np.ndarray:
        return ts.reshape((-1,) + (1,) * (self.xs.ndim - 1))

    @property
    def x1_hat(self) -> np.ndarray:
        """Predicted data endpoint at each step, x_t + (1 - t) v.

        This is where a single Euler step to t = 1 would land. Watching it
        across steps shows when the sample commits to its final content.
        """
        t = self._t_col(self.ts[:-1])
        return self.xs[:-1] + (1.0 - t) * self.vs

    @property
    def x0_hat(self) -> np.ndarray:
        """Predicted starting noise at each step, x_t - t v."""
        t = self._t_col(self.ts[:-1])
        return self.xs[:-1] - t * self.vs

    @property
    def final(self) -> np.ndarray:
        return self.xs[-1]

    @property
    def initial(self) -> np.ndarray:
        return self.xs[0]

    # IO -------------------------------------------------------------------

    def save(self, path: str | Path, run: str = "main") -> Path:
        return save_traces(path, {run: self})

    @classmethod
    def load(cls, path: str | Path, run: str | None = None) -> Trace:
        return load_trace(path, run)

    def _arrays(self) -> dict[str, np.ndarray]:
        out = {"ts": self.ts, "xs": self.xs, "vs": self.vs, "nfe": self.nfe}
        if self.stage_ts is not None:
            out["stage_ts"] = self.stage_ts
            out["stage_vs"] = self.stage_vs
        for name, arr in self.extras.items():
            out[f"extras.{name}"] = np.asarray(arr)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "num_steps": self.num_steps,
            "batch_size": self.batch_size,
            "sample_shape": list(self.sample_shape),
            "total_nfe": self.total_nfe,
            "dtype": str(self.xs.dtype),
            "has_stages": self.stage_ts is not None,
            "extras": {k: list(np.asarray(v).shape) for k, v in self.extras.items()},
            "meta": self.meta,
        }


def _check_run_name(name: str) -> None:
    if not name or _SEP in name or name == _MANIFEST_KEY:
        raise ValueError(f"invalid run name {name!r}")


def _pack(runs: Mapping[str, Trace]) -> dict[str, np.ndarray]:
    if not runs:
        raise ValueError("nothing to save")
    manifest: dict[str, Any] = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "runs": {},
    }
    arrays: dict[str, np.ndarray] = {}
    for name, trace in runs.items():
        _check_run_name(name)
        trace.validate()
        manifest["runs"][name] = trace.summary()
        for key, arr in trace._arrays().items():
            arrays[f"{name}{_SEP}{key}"] = arr
    manifest_bytes = json.dumps(manifest, default=_json_default).encode("utf-8")
    arrays[_MANIFEST_KEY] = np.frombuffer(manifest_bytes, dtype=np.uint8)
    return arrays


def save_traces(
    path: str | Path, runs: Mapping[str, Trace], compress: bool = True
) -> Path:
    """Write one or more named runs to a .fscope file."""
    path = Path(path)
    arrays = _pack(runs)
    saver = np.savez_compressed if compress else np.savez
    with open(path, "wb") as fh:
        saver(fh, **arrays)
    return path


def to_bytes(runs: Mapping[str, Trace], compress: bool = True) -> bytes:
    """Serialize runs to .fscope bytes in memory."""
    buf = io.BytesIO()
    saver = np.savez_compressed if compress else np.savez
    saver(buf, **_pack(runs))
    return buf.getvalue()


def from_bytes(blob: bytes) -> dict[str, Trace]:
    """Inverse of to_bytes."""
    return load_traces(io.BytesIO(blob))


def read_manifest(path: str | Path) -> dict[str, Any]:
    """Read only the manifest of a .fscope file, without loading arrays."""
    with np.load(_as_source(path), allow_pickle=False) as data:
        return _parse_manifest(data)


def load_traces(path: str | Path) -> dict[str, Trace]:
    """Load every run in a .fscope file, in the order they were saved."""
    with np.load(_as_source(path), allow_pickle=False) as data:
        manifest = _parse_manifest(data)
        runs: dict[str, Trace] = {}
        for name, info in manifest["runs"].items():

            def get(key: str, name: str = name) -> np.ndarray:
                return data[f"{name}{_SEP}{key}"]

            prefix = f"{name}{_SEP}extras."
            extras = {
                k[len(prefix) :]: data[k] for k in data.files if k.startswith(prefix)
            }
            has_stages = f"{name}{_SEP}stage_ts" in data.files
            runs[name] = Trace(
                ts=get("ts"),
                xs=get("xs"),
                vs=get("vs"),
                nfe=get("nfe"),
                meta=dict(info.get("meta", {})),
                stage_ts=get("stage_ts") if has_stages else None,
                stage_vs=get("stage_vs") if has_stages else None,
                extras=extras,
            )
        return runs


def load_trace(path: str | Path, run: str | None = None) -> Trace:
    """Load one run. With run=None the file must hold exactly one run."""
    runs = load_traces(path)
    if run is None:
        if len(runs) != 1:
            raise ValueError(
                f"file holds {len(runs)} runs ({', '.join(runs)}), pass run="
            )
        return next(iter(runs.values()))
    try:
        return runs[run]
    except KeyError:
        raise KeyError(f"no run {run!r} in file, found {', '.join(runs)}") from None


def _as_source(path: Any) -> Any:
    return path if hasattr(path, "read") else Path(path)


def _parse_manifest(data: Any) -> dict[str, Any]:
    if _MANIFEST_KEY not in data.files:
        raise ValueError("not a flowscope trace: manifest missing")
    manifest = json.loads(bytes(data[_MANIFEST_KEY]).decode("utf-8"))
    if manifest.get("format") != FORMAT_NAME:
        raise ValueError("not a flowscope trace: wrong format name")
    if int(manifest.get("version", 0)) > FORMAT_VERSION:
        raise ValueError(
            f"trace format version {manifest['version']} is newer than this "
            f"flowscope ({FORMAT_VERSION}), upgrade flowscope to read it"
        )
    return manifest


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot store {type(obj).__name__} in trace metadata")


def is_trace_file(path: str | Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return f"{_MANIFEST_KEY}.npy" in zf.namelist()
    except (zipfile.BadZipFile, OSError):
        return False
