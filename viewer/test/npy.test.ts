import { describe, expect, it } from "vitest";
import { parseNpy } from "../src/lib/npy";

type Ctor = { new (n: number): ArrayLike<number | bigint> & { buffer: ArrayBufferLike } };

function buildNpy(descr: string, shape: number[], payload: Uint8Array, version = 1, fortran = false): Uint8Array {
  const shapeStr = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(", ")})`;
  let header = `{'descr': '${descr}', 'fortran_order': ${fortran ? "True" : "False"}, 'shape': ${shapeStr}, }`;
  const pre = version === 1 ? 10 : 12;
  const pad = 64 - ((pre + header.length + 1) % 64);
  header = header + " ".repeat(pad % 64) + "\n";
  const head = new TextEncoder().encode(header);
  const out = new Uint8Array(pre + head.length + payload.length);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, version, 0]);
  const view = new DataView(out.buffer);
  if (version === 1) view.setUint16(8, head.length, true);
  else view.setUint32(8, head.length, true);
  out.set(head, pre);
  out.set(payload, pre + head.length);
  return out;
}

function bytesOf<T extends ArrayLike<number | bigint> & { buffer: ArrayBufferLike }>(Kind: Ctor, values: (number | bigint)[]): Uint8Array {
  const arr = new Kind(values.length) as unknown as { [i: number]: number | bigint; buffer: ArrayBufferLike };
  values.forEach((v, i) => (arr[i] = v));
  return new Uint8Array(arr.buffer as ArrayBuffer) as unknown as Uint8Array & T;
}

describe("parseNpy", () => {
  it("reads float32 with a version 1 header", () => {
    const a = parseNpy(buildNpy("<f4", [2, 3], bytesOf(Float32Array, [0, 1, 2, 3, 4, 5.5])));
    expect(a.dtype).toBe("<f4");
    expect(a.shape).toEqual([2, 3]);
    expect(a.data).toBeInstanceOf(Float32Array);
    expect(Array.from(a.data as Float32Array)).toEqual([0, 1, 2, 3, 4, 5.5]);
  });

  it("keeps float64 as Float64Array with a version 2 header", () => {
    const a = parseNpy(buildNpy("<f8", [3], bytesOf(Float64Array, [0.1, -2, 1e-300]), 2));
    expect(a.data).toBeInstanceOf(Float64Array);
    expect(Array.from(a.data as Float64Array)).toEqual([0.1, -2, 1e-300]);
  });

  it("reads int64, int32, int16 and uint16 with a version 3 header", () => {
    const i8 = parseNpy(buildNpy("<i8", [2], bytesOf(BigInt64Array as unknown as Ctor, [3n, -4n]), 3));
    expect(i8.data).toBeInstanceOf(BigInt64Array);
    expect(Array.from(i8.data as BigInt64Array)).toEqual([3n, -4n]);
    const i4 = parseNpy(buildNpy("<i4", [2], bytesOf(Int32Array, [7, -9]), 3));
    expect(Array.from(i4.data as Int32Array)).toEqual([7, -9]);
    const i2 = parseNpy(buildNpy("<i2", [2], bytesOf(Int16Array, [-1, 300])));
    expect(Array.from(i2.data as Int16Array)).toEqual([-1, 300]);
    const u2 = parseNpy(buildNpy("<u2", [1], bytesOf(Uint16Array, [65535])));
    expect(Array.from(u2.data as Uint16Array)).toEqual([65535]);
  });

  it("reads uint8 and bool, including scalars and empty arrays", () => {
    const u1 = parseNpy(buildNpy("|u1", [4], new Uint8Array([1, 2, 3, 255])));
    expect(Array.from(u1.data as Uint8Array)).toEqual([1, 2, 3, 255]);
    const b1 = parseNpy(buildNpy("|b1", [2], new Uint8Array([1, 0])));
    expect(b1.dtype).toBe("|b1");
    const scalar = parseNpy(buildNpy("<f8", [], bytesOf(Float64Array, [42])));
    expect(scalar.shape).toEqual([]);
    expect(scalar.data[0]).toBe(42);
    const empty = parseNpy(buildNpy("<f4", [0, 3], new Uint8Array(0)));
    expect(empty.data.length).toBe(0);
  });

  it("works on an unaligned slice of a larger buffer", () => {
    const npy = buildNpy("<f8", [2], bytesOf(Float64Array, [1.5, 2.5]));
    const big = new Uint8Array(npy.length + 3);
    big.set(npy, 3);
    const a = parseNpy(big.subarray(3));
    expect(Array.from(a.data as Float64Array)).toEqual([1.5, 2.5]);
  });

  it("rejects fortran order, big-endian data, bad magic and truncation", () => {
    expect(() => parseNpy(buildNpy("<f4", [2, 2], new Uint8Array(16), 1, true))).toThrow(/fortran/);
    expect(() => parseNpy(buildNpy(">f4", [1], new Uint8Array(4)))).toThrow(/big-endian/);
    expect(() => parseNpy(new Uint8Array(16))).toThrow(/magic/);
    expect(() => parseNpy(buildNpy("<f8", [4], new Uint8Array(8)))).toThrow(/truncated/);
    expect(() => parseNpy(buildNpy("<c16", [1], new Uint8Array(16)))).toThrow(/unsupported/);
  });
});
