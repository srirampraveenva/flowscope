import { describe, expect, it } from "vitest";
import { ApiError, parseField, parseSensitivity } from "../src/lib/api";
import { fieldBounds, fieldKey } from "../src/lib/field";
import { barForStep } from "../src/components/SensitivityChart";

describe("parseSensitivity", () => {
  const body = {
    run: "heun-4",
    t: [0, 0.5],
    steps: [0, 2],
    mean: [1.5, null],
    per_sample: [
      [1, 2],
      [null, 3],
    ],
  };

  it("reads the response and turns null into NaN", () => {
    const s = parseSensitivity(body);
    expect(s.run).toBe("heun-4");
    expect(s.steps).toEqual([0, 2]);
    expect(s.mean[0]).toBe(1.5);
    expect(s.mean[1]).toBeNaN();
    expect(s.perSample[1][0]).toBeNaN();
    expect(s.perSample[1][1]).toBe(3);
  });

  it("rejects malformed responses", () => {
    expect(() => parseSensitivity(null)).toThrow(ApiError);
    expect(() => parseSensitivity({ ...body, run: 3 })).toThrow(ApiError);
    expect(() => parseSensitivity({ ...body, mean: [1] })).toThrow(/lengths/);
    expect(() => parseSensitivity({ ...body, steps: [0, 1.5] })).toThrow(ApiError);
    expect(() => parseSensitivity({ ...body, t: [0, "x"] })).toThrow(ApiError);
    expect(() => parseSensitivity({ ...body, per_sample: "x" })).toThrow(ApiError);
  });
});

describe("parseField", () => {
  const body = {
    t: 0.25,
    bounds: [-1, 1, -2, 2],
    grid: 2,
    u: [
      [1, 2],
      [3, null],
    ],
    v: [
      [5, 6],
      [7, 8],
    ],
  };

  it("flattens rows in order", () => {
    const f = parseField(body);
    expect(f.grid).toBe(2);
    expect(f.bounds).toEqual([-1, 1, -2, 2]);
    expect(Array.from(f.v)).toEqual([5, 6, 7, 8]);
    expect(f.u[2]).toBe(3);
    expect(f.u[3]).toBeNaN();
  });

  it("rejects malformed responses", () => {
    expect(() => parseField({ ...body, grid: 3 })).toThrow(ApiError);
    expect(() => parseField({ ...body, bounds: [0, 1] })).toThrow(ApiError);
    expect(() => parseField({ ...body, v: [[1, 2], [3]] })).toThrow(ApiError);
    expect(() => parseField({ ...body, t: "0" })).toThrow(ApiError);
  });
});

describe("field cache helpers", () => {
  it("keys ignore float noise but not real changes", () => {
    const a = { model: "m", t: 0.1 + 0.2, bounds: [-1, 1, -1, 1] as [number, number, number, number], grid: 24 };
    expect(fieldKey(a)).toBe(fieldKey({ ...a, t: 0.3 }));
    expect(fieldKey(a)).not.toBe(fieldKey({ ...a, t: 0.31 }));
    expect(fieldKey(a)).not.toBe(fieldKey({ ...a, model: "n" }));
    expect(fieldKey(a)).not.toBe(fieldKey({ ...a, grid: 12 }));
  });

  it("bounds are square, cover the region and snap small moves", () => {
    const [x0, x1, y0, y1] = fieldBounds(-3.1, 2.9, -1.2, 1.4);
    expect(x1 - x0).toBeCloseTo(y1 - y0, 9);
    expect(x0).toBeLessThanOrEqual(-3.1);
    expect(x1).toBeGreaterThanOrEqual(2.9);
    expect(y0).toBeLessThanOrEqual(-1.2);
    expect(y1).toBeGreaterThanOrEqual(1.4);
    expect(fieldBounds(-3.1, 2.9, -1.2, 1.4)).toEqual(fieldBounds(-3.11, 2.91, -1.2, 1.4));
  });
});

describe("barForStep", () => {
  it("picks the last chosen step at or before the current one", () => {
    expect(barForStep([0, 5, 10], 0)).toBe(0);
    expect(barForStep([0, 5, 10], 7)).toBe(1);
    expect(barForStep([0, 5, 10], 20)).toBe(2);
    expect(barForStep([3, 5], 1)).toBe(-1);
  });
});
