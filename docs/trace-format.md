# Trace file format (.fscope)

A `.fscope` file is a numpy `.npz` archive, so it is a zip file with one `.npy` member per array. `save_traces` compresses it with deflate. Every member is a plain numeric array, and readers never unpickle anything.

## Members

- `manifest.json.npy` is the manifest, stored as a 1-D `uint8` array of UTF-8 JSON bytes
- `<run>/ts.npy`, `<run>/xs.npy`, `<run>/vs.npy` and `<run>/nfe.npy` are the trajectory of each run
- `<run>/stage_ts.npy` and `<run>/stage_vs.npy` exist only if the run recorded solver stages
- `<run>/extras.<name>.npy` is the output of probe `<name>`, one entry per step

Run names can't contain `/`.

## Arrays

S is the number of solver steps, B the batch size and D the shape of one sample.

| field | shape | dtype | meaning |
| --- | --- | --- | --- |
| ts | (S+1,) | float64 | times, strictly increasing from 0 (noise) to 1 (data) |
| xs | (S+1, B, *D) | float32 or float64 | state at each time |
| vs | (S, B, *D) | same as xs | velocity at (xs[k], ts[k]) |
| nfe | (S,) | int64 | velocity evaluations in step k |
| stage_ts | (S, K) | float64 | time of each solver stage |
| stage_vs | (S, K, B, *D) | same as xs | velocity at each solver stage |
| extras.name | (S, ...) | any numeric | probe output per step |

Two quantities are not stored because readers can compute them:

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

Runs are listed in the order they were saved. A reader rejects a file with a `version` newer than it supports.

## Metadata keys the viewer reads

All of them are optional.

- `data_kind` is `"points"` for 2-D points, `"image"` for images and `"vector"` for everything else. Without it the viewer goes by `sample_shape`: `[2]` is points, two or three dimensions is an image, anything else is a vector.
- `layout` is `"HW"`, `"CHW"` or `"HWC"` for images, with `"CHW"` as the default for three dimensions.
- `value_range` is the `[lo, hi]` range mapped to pixel values, `[-1, 1]` by default.
- `model` is the model name. The live server uses it to re-run the run.
- `seed` is the seed for the starting noise.
- `solver`, `solver_order`, `schedule`, `schedule_kwargs` and `num_steps` come from `record`.
- `branched_from_step` and `edited` come from `resume` and `branch`.

## Extras the viewer reads

- `preview`: decoded images of `x1_hat`, uint8 with shape (S, B, H, W, C) and C of 1 or 3. Image runs show it as a "decoded" row. At the final state the viewer shows the last step's preview.
