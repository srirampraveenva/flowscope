# Live server API

`flowscope serve` starts a local HTTP server for the viewer. If it has a model, it can also re-run sampling. Every endpoint that returns trajectories sends `.fscope` bytes (`Content-Type: application/octet-stream`), so the viewer reads the same format from a file and from the server. POST /api/sensitivity and POST /api/field return JSON.

Request bodies are JSON. Errors come back as `{"error": "<message>"}` with one of these status codes:

- 400 for a bad request
- 404 for an unknown run or model, and for GET /api/trace when the server holds no runs
- 405 for a wrong method
- 409 for a live request when the server has no model, or not the model a run came from
- 413 for a body over 64 MB
- 500 for anything else

Run names are always unique. If a name is taken, the server adds `-2`, `-3` and so on, so read the names from the returned file.

## GET /api/health

```json
{"ok": true, "version": "0.1.0", "live": true, "models": ["gmm:eight_gaussians", "gmm:glyphs"], "solvers": ["euler", "midpoint", "heun", "rk4"], "schedules": ["uniform", "shifted", "cosine"], "runs": ["main"]}
```

`live` is true when the server has a velocity function to call. `runs` lists the runs it holds in memory.

## GET /api/trace

All runs the server holds, as one `.fscope` file. The viewer loads this on start when the server hosts it.

## POST /api/record

Samples a new run from fresh noise.

```json
{"model": "gmm:glyphs", "solver": "heun", "num_steps": 20, "schedule": "uniform", "schedule_kwargs": {}, "seed": 0, "batch_size": 8, "name": "heun-20"}
```

`model` is needed only when the server has more than one. The defaults are heun, 20 steps, the uniform schedule, seed 0 and batch size 8, and `name` defaults to `"<solver>-<num_steps>"`. The server keeps the new run and returns it.

## POST /api/branch

Edits the state of a run at one step and re-runs the steps after it.

```json
{"run": "heun-20", "step": 6, "edit": {"kind": "noise", "scale": 0.5, "seed": 1, "mask": null, "samples": null}, "name": null}
```

There are three kinds of edit:

- `noise` adds Gaussian noise with standard deviation `scale`, drawn with `seed`
- `scale` multiplies the state by `scale`
- `set` replaces the state with `values`, a flat list of B times prod(D) numbers

`mask` is optional. It is a flat list of prod(D) numbers in [0, 1] that limits the edit to part of each sample, blended as `x + mask * (edited - x)`. For images it is the brush mask over pixels and channels in the run's layout. `samples` is an optional list of batch indices to edit, and the other samples stay as they were.

The new run is called `"<run>@<step>"` unless `name` is set. Its metadata has `branched_from_step`, `parent` and `edit`. The server keeps branch runs.

## POST /api/compare

Samples the starting noise of an existing run again with other solver settings and an accurate reference.

```json
{"run": "heun-20", "configs": [{"solver": "euler", "num_steps": 10}, {"solver": "heun", "num_steps": 5}], "reference": {"solver": "rk4", "num_steps": 100}}
```

The response has the original run, one run per config and the reference in one file. Config runs are called `"<solver>-<num_steps>"` and the reference is called `"reference"`. Each has `compare_group` in its metadata, set to the name of the original run. The reference defaults to rk4 with 100 steps, and `"reference": null` skips it. Configs use the original run's schedule unless they set one.

The server keeps the config runs and the reference under the names in the response, so they show up in GET /api/trace and can be branched. A second compare gets new names such as `"euler-10-2"` and `"reference-2"`. If any run fails, the server keeps none of them.

## POST /api/sensitivity

Measures how much a small change to the state at each step moves the final sample. Needs the model the run came from.

```json
{"run": "heun-20", "scale": 0.05, "seed": 0, "steps": null}
```

For each chosen step k, Gaussian noise with standard deviation `scale` (drawn once with `seed` and reused at every step) is added to the state at step k, the rest of the run is integrated again with the run's solver and schedule, and the result is the norm of the change in the final sample over the norm of the noise. Values above 1 mean changes made at that step grow by the end, values below 1 mean they shrink. This is `flowscope.diagnostics.sensitivity`.

`steps` is a list of step indices in [0, S - 1], at most 50. With `null` the server uses every step, or 50 evenly spaced steps including the first and the last when the run has more than 50. Each step costs one re-run of the tail of the run, so the server refuses a request whose total work (velocity evaluations times batch size times sample size) is over 2e8 with a 400. Pass fewer steps in that case.

```json
{"run": "heun-20", "t": [0.0, 0.05], "steps": [0, 1], "mean": [3.4, 3.43], "per_sample": [[3.1, 3.7], [3.2, 3.66]]}
```

`t` holds the time at the start of each chosen step. `mean` is the batch mean per step and `per_sample` has one row per step and one column per sample. A non-finite value is sent as `null`.

## POST /api/field

Evaluates the velocity of a model with sample shape `[2]` on a regular grid, for drawing the field behind 2-D points.

```json
{"model": "gmm:eight_gaussians", "t": 0.5, "bounds": [-3, 3, -3, 3], "grid": 24}
```

`model` is needed only when the server has more than one. `t` must lie in [0, 1], `bounds` is `[xmin, xmax, ymin, ymax]` with xmin < xmax and ymin < ymax, and `grid` is the number of points per axis, from 2 to 64, default 24. A model with another sample shape gives a 400.

```json
{"t": 0.5, "bounds": [-3, 3, -3, 3], "grid": 24, "u": [[...]], "v": [[...]]}
```

`u` and `v` are the x and y components of the velocity, each `grid` rows of `grid` values. Row i is at y = ymin + i (ymax - ymin) / (grid - 1) and column j at x = xmin + j (xmax - xmin) / (grid - 1), so the first row is the bottom edge. A non-finite value is sent as `null`.

## GET /

The built viewer. If `src/flowscope/_viewer` is missing, this page says how to build it.
