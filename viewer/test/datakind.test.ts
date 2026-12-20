import { describe, expect, it } from "vitest";
import { dataKind, imageGeometry, pixelIndex, toRGBA, valueRange } from "../src/lib/datakind";

const r = (sampleShape: number[], meta: Record<string, unknown> = {}) => ({ sampleShape, meta });

describe("dataKind", () => {
  it("uses meta.data_kind when present", () => {
    expect(dataKind(r([2], { data_kind: "vector" }))).toBe("vector");
    expect(dataKind(r([64], { data_kind: "image" }))).toBe("image");
  });

  it("guesses from sample_shape", () => {
    expect(dataKind(r([2]))).toBe("points");
    expect(dataKind(r([16, 16]))).toBe("image");
    expect(dataKind(r([3, 16, 16]))).toBe("image");
    expect(dataKind(r([3]))).toBe("vector");
    expect(dataKind(r([128]))).toBe("vector");
    expect(dataKind(r([2, 3, 4, 5]))).toBe("vector");
    expect(dataKind(r([2], { data_kind: "nonsense" }))).toBe("points");
  });
});

describe("image helpers", () => {
  it("resolves layouts", () => {
    expect(imageGeometry(r([4, 5]))).toEqual({ layout: "HW", height: 4, width: 5, channels: 1 });
    expect(imageGeometry(r([3, 4, 5]))).toEqual({ layout: "CHW", channels: 3, height: 4, width: 5 });
    expect(imageGeometry(r([4, 5, 3], { layout: "HWC" }))).toEqual({ layout: "HWC", height: 4, width: 5, channels: 3 });
  });

  it("indexes pixels per layout", () => {
    const chw = imageGeometry(r([3, 4, 5]));
    expect(pixelIndex(chw, 2, 1, 3)).toBe(2 * 20 + 1 * 5 + 3);
    const hwc = imageGeometry(r([4, 5, 3], { layout: "HWC" }));
    expect(pixelIndex(hwc, 2, 1, 3)).toBe((1 * 5 + 3) * 3 + 2);
  });

  it("maps values through value_range", () => {
    expect(valueRange(r([2]))).toEqual([-1, 1]);
    expect(valueRange(r([2], { value_range: [0, 1] }))).toEqual([0, 1]);
    const g = imageGeometry(r([1, 2]));
    const px = toRGBA([-1, 1], g, [-1, 1]);
    expect(Array.from(px)).toEqual([0, 0, 0, 255, 255, 255, 255, 255]);
  });
});
