"""Command line interface: flowscope demo, info, serve and models."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .trace import Trace, load_traces, read_manifest, save_traces

__all__ = ["main", "DEMO_RUNS"]

# (run name, solver, num_steps). Every run starts from the same noise.
DEMO_RUNS: tuple[tuple[str, str, int], ...] = (
    ("euler-8", "euler", 8),
    ("euler-32", "euler", 32),
    ("heun-8", "heun", 8),
    ("rk4-8", "rk4", 8),
    ("reference", "rk4", 200),
)

_TOY_MISSING = (
    "flowscope.toy is not available in this installation, so there are no "
    "built-in models"
)


class CliError(Exception):
    """A user-facing error that ends the command with exit status 1."""


def _toy() -> Any:
    from .server import toy_module

    toy = toy_module()
    if toy is None:
        raise CliError(_TOY_MISSING)
    return toy


def _load_model(spec: str) -> Any:
    from .models import ModelLoadError, load_model

    try:
        return load_model(spec)
    except ModelLoadError as exc:
        raise CliError(str(exc)) from None


def _load_file(path: str) -> dict[str, Trace]:
    p = Path(path)
    if not p.is_file():
        raise CliError(f"no such file: {path}")
    try:
        return load_traces(p)
    except (ValueError, OSError, KeyError) as exc:
        raise CliError(f"cannot read {path}: {exc}") from None


# Commands -------------------------------------------------------------------


def _cmd_models(args: argparse.Namespace) -> int:
    toy = _toy()
    for name in toy.list_models():
        print(name)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .server import record_model_run

    _toy()
    model = _load_model(args.model)
    if args.batch_size < 1:
        raise CliError("--batch-size must be at least 1")
    if args.seed < 0:
        raise CliError("--seed must be non-negative")
    noise = model.sample_noise(args.batch_size, args.seed)
    runs: dict[str, Trace] = {}
    for name, solver, num_steps in DEMO_RUNS:
        runs[name] = record_model_run(
            model,
            solver=solver,
            num_steps=num_steps,
            seed=args.seed,
            x0=noise,
        )
    out = save_traces(args.out, runs)
    print(f"wrote {len(runs)} runs of {model.name} to {out}")
    for name, trace in runs.items():
        print(f"  {name:<10} {trace.num_steps:>4} steps  {trace.total_nfe:>4} nfe")
    print(f"open it with: flowscope serve {out}")
    return 0


def _format_run(name: str, info: dict[str, Any]) -> str:
    meta = info.get("meta", {}) or {}
    shape = "x".join(str(d) for d in info.get("sample_shape", [])) or "scalar"
    parts = [
        f"{info.get('num_steps')} steps",
        f"batch {info.get('batch_size')}",
        f"shape {shape}",
        f"{info.get('total_nfe')} nfe",
        str(info.get("dtype")),
    ]
    if info.get("has_stages"):
        parts.append("stages")
    lines = [f"{name}: " + ", ".join(parts)]
    keys = ("model", "solver", "schedule", "seed", "parent", "branched_from_step")
    shown = [f"{k}={meta[k]}" for k in keys if k in meta]
    if shown:
        lines.append("  " + " ".join(shown))
    extras = info.get("extras") or {}
    if extras:
        lines.append(
            "  extras: " + ", ".join(f"{k} {list(v)}" for k, v in extras.items())
        )
    return "\n".join(lines)


def _cmd_info(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        raise CliError(f"no such file: {args.file}")
    try:
        manifest = read_manifest(path)
    except (ValueError, OSError, KeyError) as exc:
        raise CliError(f"cannot read {args.file}: {exc}") from None
    runs_info: dict[str, Any] = manifest.get("runs", {})
    if args.reference is not None and args.reference not in runs_info:
        raise CliError(
            f"no run {args.reference!r} in file, found {', '.join(runs_info)}"
        )

    print(f"{path}: {len(runs_info)} run(s), format version {manifest.get('version')}")
    for name, info in runs_info.items():
        print(_format_run(name, info))

    try:
        from .diagnostics import report
    except ImportError:
        return 0

    traces = _load_file(args.file)
    ref_name = args.reference
    if ref_name is None and "reference" in traces:
        ref_name = "reference"
    reference = traces.get(ref_name) if ref_name is not None else None
    for name, trace in traces.items():
        print()
        print(f"== {name}")
        ref = None if name == ref_name else reference
        if ref is not None and ref.xs.shape[1:] != trace.xs.shape[1:]:
            ref = None
        try:
            print(report(trace, reference=ref))
        except ValueError as exc:
            print(f"(no comparison with {ref_name}: {exc})")
            print(report(trace))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import Session, serve

    runs: dict[str, Trace] = {}
    for path in args.files:
        for name, trace in _load_file(path).items():
            runs[Session._unique(name, runs)] = trace
    models: list[Any] = [_load_model(name) for name in args.model or []]
    if not runs and not models:
        from .server import toy_module

        toy = toy_module()
        if toy is not None:
            models = [toy.get_model(name) for name in toy.list_models()]
    serve(
        traces=runs,
        models=models,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


# Parser ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flowscope",
        description="Record, replay and inspect flow matching sampling trajectories.",
    )
    parser.add_argument(
        "--version", action="version", version=f"flowscope {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    p = sub.add_parser("demo", help="record a solver comparison on a toy model")
    p.add_argument(
        "--model", default="gmm:glyphs", help="toy model name or module:attribute"
    )
    p.add_argument("--out", default="flowscope-demo.fscope", help="output file")
    p.add_argument("--seed", type=int, default=0, help="noise seed")
    p.add_argument("--batch-size", type=int, default=8, help="number of samples")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("info", help="summarize a .fscope file")
    p.add_argument("file", help="trace file")
    p.add_argument(
        "--reference",
        default=None,
        help="run to compare the others against (default: a run named reference)",
    )
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("serve", help="open trace files in the viewer")
    p.add_argument("files", nargs="*", metavar="FILE", help="trace files to load")
    p.add_argument(
        "--model",
        action="append",
        metavar="SPEC",
        help=(
            "model to attach for live sampling, a toy model name or "
            "module:attribute / file.py:attribute (repeatable)"
        ),
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("models", help="list the built-in toy models")
    p.set_defaults(func=_cmd_models)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CliError as exc:
        print(f"flowscope: error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"flowscope: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
