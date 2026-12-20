"""Write the example traces used by the static viewer to examples/data/.

Each file holds the same solver comparison as `flowscope demo`: euler-8,
euler-32, heun-8, rk4-8 and an rk4 reference, all from the same noise. The
glyphs reference uses 40 steps instead of 200 to keep the file near 1.5 MB.
On that model the final samples of rk4-40 and rk4-200 differ by about 1e-5
RMS, against 2e-3 for rk4-8, the closest of the compared runs.

Run from the repository root with flowscope installed:

    python scripts/make_examples.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flowscope.cli import DEMO_RUNS
from flowscope.server import record_model_run
from flowscope.toy import get_model
from flowscope.trace import Trace, save_traces

SEED = 0

# (file stem, toy model, batch size, reference steps, title, description)
EXAMPLES: tuple[tuple[str, str, int, int, str, str], ...] = (
    (
        "eight-gaussians",
        "gmm:eight_gaussians",
        64,
        200,
        "Eight Gaussians",
        "2-D mixture of eight Gaussians, 64 samples. Euler, Heun and RK4 at 8 "
        "steps, Euler at 32 and an RK4 reference at 200.",
    ),
    (
        "glyphs",
        "gmm:glyphs",
        8,
        40,
        "Glyphs",
        "16x16 grayscale glyph images, 8 samples. Euler, Heun and RK4 at 8 "
        "steps, Euler at 32 and an RK4 reference at 40.",
    ),
)


def record_comparison(
    model_name: str, batch_size: int, reference_steps: int, seed: int
) -> dict[str, Trace]:
    model = get_model(model_name)
    noise = model.sample_noise(batch_size, seed)
    runs = {}
    for name, solver, num_steps in DEMO_RUNS:
        if name == "reference":
            num_steps = reference_steps
        runs[name] = record_model_run(
            model, solver=solver, num_steps=num_steps, seed=seed, x0=noise
        )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "examples" / "data",
        help="output directory (default: examples/data)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = []
    for stem, model_name, batch_size, ref_steps, title, description in EXAMPLES:
        runs = record_comparison(model_name, batch_size, ref_steps, SEED)
        path = save_traces(args.out / f"{stem}.fscope", runs)
        size_kb = Path(path).stat().st_size / 1024
        print(f"{path}: {len(runs)} runs, {size_kb:.0f} KB")
        index.append(
            {"file": f"{stem}.fscope", "title": title, "description": description}
        )

    index_path = args.out / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    print(f"{index_path}: {len(index)} examples")


if __name__ == "__main__":
    main()
