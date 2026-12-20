# Live server API

`flowscope serve` starts a local HTTP server that serves the viewer and, when it has a model, re-runs sampling on request. Every endpoint that returns trajectories answers with `.fscope` bytes (`Content-Type: application/octet-stream`), so the viewer parses one format whether it opened a file or asked the server.

All request bodies are JSON. Errors come back as JSON `{"error": "<message>"}` with status 400 (bad request), 404 (unknown run or model) or 409 (live action requested but the server has no model).

## GET /api/health

```json
{"ok": true, "version": "0.1.0", "live": true, "models": ["gmm:eight_gaussians", "gmm:glyphs"], "solvers": ["euler", "midpoint", "heun", "rk4"], "schedules": ["uniform", "shifted", "cosine"], "runs": ["main"]}
```

`live` is true when the server can call a velocity function. `runs` lists the runs it holds in memory.

## GET /api/trace

Returns every run the server holds as one `.fscope` file.

## POST /api/record

Starts a new run from fresh noise.

```json
{"model": "gmm:glyphs", "solver": "heun", "num_steps": 20, "schedule": "uniform", "schedule_kwargs": {}, "seed": 0, "batch_size": 8, "name": "heun-20"}
```

Only `model` is required when the server has more than one. `name` defaults to `"<solver>-<num_steps>"`. The new run is kept in memory and returned.

## POST /api/branch

Edits the state of an existing run at one step and re-runs the rest.

```json
{"run": "heun-20", "step": 6, "edit": {"kind": "noise", "scale": 0.5, "seed": 1, "mask": null, "samples": null}, "name": null}
```

Edit kinds:

- `noise`: add Gaussian noise of standard deviation `scale`, drawn with `seed`.
- `scale`: multiply the state by `scale`.
- `set`: replace the state with `values`, a flat list with B times prod(D) numbers.

`mask` is optional and restricts the edit to some elements of each sample. It is a flat list of prod(D) numbers in [0, 1], applied to every sample. For images this is a brush mask over pixels and channels in the run's layout. `samples` optionally lists the batch indices to edit; the rest stay as they were. The returned run is named `"<run>@<step>"` unless `name` is given, and it carries `branched_from_step` and `parent` in its metadata.

## POST /api/compare

Re-runs an existing run's starting noise with other solver settings and a high-accuracy reference.

```json
{"run": "heun-20", "configs": [{"solver": "euler", "num_steps": 10}, {"solver": "heun", "num_steps": 5}], "reference": {"solver": "rk4", "num_steps": 100}}
```

Returns the original run, every config run and the reference run in one file. Config runs are named `"<solver>-<num_steps>"` and the reference `"reference"`. Each carries `compare_group` in its metadata, set to the original run's name.

## GET /

Serves the built viewer. GET /api/trace is what the viewer loads on start when it is served by the server.
