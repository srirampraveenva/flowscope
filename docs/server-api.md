# Live server API

`flowscope serve` starts a local HTTP server for the viewer. If it has a model, it can also re-run sampling. Every endpoint that returns trajectories sends `.fscope` bytes (`Content-Type: application/octet-stream`), so the viewer reads the same format from a file and from the server.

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

The server does not keep compare runs, so they can't be branched and are not part of GET /api/trace.

## GET /

The built viewer. If `src/flowscope/_viewer` is missing, this page says how to build it.
