# Trace file format (.fscope)

A `.fscope` file is a numpy `.npz` archive, a zip file with one `.npy` member per array. Files written by `save_traces` use deflate compression. Readers must not unpickle anything, so every member is a plain numeric array.

## Members

- `manifest.json.npy` holds the manifest as a 1-D `uint8` array of UTF-8 JSON bytes.
- `<run>/ts.npy`, `<run>/xs.npy`, `<run>/vs.npy` and `<run>/nfe.npy` hold the trajectory of each run.
- `<run>/stage_ts.npy` and `<run>/stage_vs.npy` are present when the run recorded solver stages.
- `<run>/extras.<name>.npy` holds the output of probe `<name>`, one entry per step.

Run names never contain `/`.

## Arrays

With S solver steps, batch size B and per-sample shape D:

| field | shape | dtype | meaning |
| --- | --- | --- | --- |
| ts | (S+1,) | float64 | times, strictly increasing from 0 (noise) to 1 (data) |
| xs | (S+1, B, *D) | float32 or float64 | state at each time |
| vs | (S, B, *D) | as xs | velocity at (xs[k], ts[k]) |
| nfe | (S,) | int64 | velocity evaluations used by step k |
| stage_ts | (S, K) | float64 | time of every solver stage |
| stage_vs | (S, K, B, *D) | as xs | velocity at every solver stage |
| extras.name | (S, ...) | any numeric | per-step probe output |

Derived quantities are computed by readers and not stored:

- predicted endpoint `x1_hat[k] = xs[k] + (1 - ts[k]) * vs[k]`
- predicted noise `x0_hat[k] = xs[k] - ts[k] * vs[k]`

## Manifest

```json
{
  "format": "flowscope-trace",
  "version": 1,
  "runs": {
    "main": {
      "num_steps": 20,
      "batch_size": 8,
      "sample_shape": [2],
      "total_nfe": 40,
      "dtype": "float32",
      "has_stages": false,
      "extras": {"preview": [20, 8, 16, 16]},
      "meta": {"solver": "heun", "schedule": "uniform", "model": "gmm:eight_gaussians"}
    }
  }
}
```

Runs appear in the order they were saved. Readers reject files whose `version` is newer than they support.

## Metadata keys the viewer understands

All keys are optional.

- `data_kind`: `"points"` for 2-D point clouds, `"image"` for images, `"vector"` for anything else. Without it the viewer guesses from `sample_shape`: `[2]` is points, two or three dimensions is an image, anything else is a vector.
- `layout`: `"HW"`, `"CHW"` or `"HWC"` for images. Default `"CHW"` for three dimensions.
- `value_range`: `[lo, hi]` used to map image values to pixels. Default `[-1, 1]`.
- `model`: the model name, used by the live server to re-run the run.
- `seed`: the seed used to draw the starting noise.
- `solver`, `solver_order`, `schedule`, `schedule_kwargs`, `num_steps`: written by `record`.
- `branched_from_step`, `edited`: written by `resume` and `branch`.
