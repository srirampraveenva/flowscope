import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parseFscope, type Run } from "../src/lib/fscope";
import {
  batchMean,
  endpointChange,
  endpointDrift,
  finalError,
  stepCosine,
  straightness,
  velocityNorm,
  type Matrix,
} from "../src/lib/diagnostics";

const fixture = (name: string) => new URL(`./fixtures/${name}`, import.meta.url);
const file = parseFscope(new Uint8Array(readFileSync(fixture("runs.fscope"))));
const expected = JSON.parse(readFileSync(fixture("expected.json"), "utf-8"));
const run = (name: string): Run => file.runs.find((r) => r.name === name)!;

function expectMatrix(m: Matrix, want: number[][]) {
  expect(m.rows).toBe(want.length);
  want.forEach((row, r) => {
    expect(m.cols).toBe(row.length);
    row.forEach((v, c) => expect(m.data[r * m.cols + c]).toBeCloseTo(v, 9));
  });
}

describe("diagnostics match flowscope", () => {
  for (const r of file.runs) {
    const e = expected[r.name];
    it(`${r.name}: per-step diagnostics`, () => {
      expectMatrix(velocityNorm(r), e.velocity_norm);
      expectMatrix(stepCosine(r), e.step_cosine);
      expectMatrix(endpointDrift(r), e.endpoint_drift);
      expectMatrix(endpointChange(r), e.endpoint_change);
      Array.from(straightness(r)).forEach((v, b) => expect(v).toBeCloseTo(e.straightness[b], 9));
    });
  }

  it("final error against a reference with the same start", () => {
    for (const [name, ref] of [["heun", "reference"], ["euler", "reference"], ["image@3", "image"]]) {
      const got = finalError(run(name), run(ref));
      expect(got).not.toBeNull();
      Array.from(got!).forEach((v, b) => expect(v).toBeCloseTo(expected.final_error[name][b], 6));
    }
  });

  it("final error is null when starts differ", () => {
    expect(finalError(run("other"), run("reference"))).toBeNull();
    expect(finalError(run("image"), run("heun"))).toBeNull();
  });

  it("batch mean averages each row", () => {
    const m = { rows: 2, cols: 2, data: new Float64Array([1, 3, NaN, 4]) };
    expect(Array.from(batchMean(m))).toEqual([2, 4]);
  });
});
