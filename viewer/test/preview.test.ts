import { describe, expect, it } from "vitest";
import { previewOf, previewRGBA } from "../src/lib/datakind";
import type { NpyArray } from "../src/lib/npy";

function run(shape: number[], dtype: NpyArray["dtype"] = "|u1") {
  const n = shape.reduce((a, b) => a * b, 1);
  const data = dtype === "|u1" ? Uint8Array.from({ length: n }, (_, i) => i % 256) : new Float32Array(n);
  return { steps: shape[0], batch: shape[1], extras: { preview: { dtype, shape, data } as NpyArray } };
}

describe("previews", () => {
  it("reads uint8 (S, B, H, W, 3) previews", () => {
    const p = previewOf(run([2, 2, 2, 3, 3]))!;
    expect(p).toMatchObject({ width: 3, height: 2, channels: 3 });
    const px = previewRGBA(p, 2, 2, 1, 1);
    // step 1, sample 1 starts at (1 * 2 + 1) * 6 pixels * 3 channels = 54
    expect(Array.from(px.slice(0, 4))).toEqual([54, 55, 56, 255]);
  });

  it("shows the last step's preview at the final state", () => {
    const p = previewOf(run([2, 1, 1, 1, 1]))!;
    expect(Array.from(previewRGBA(p, 2, 1, 2, 0))).toEqual([1, 1, 1, 255]);
  });

  it("ignores previews with the wrong shape or dtype", () => {
    expect(previewOf({ ...run([3, 2, 2, 3, 3]), steps: 2 })).toBeNull();
    expect(previewOf(run([2, 2, 2, 3, 4]))).toBeNull();
    expect(previewOf(run([2, 2, 2, 3, 3], "<f4"))).toBeNull();
    expect(previewOf({ steps: 2, batch: 2, extras: {} })).toBeNull();
  });
});
