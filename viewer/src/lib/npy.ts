// Parser for numpy .npy files (format versions 1, 2 and 3).
// Only little-endian, C-ordered arrays of a fixed set of dtypes are accepted.

export type DType = "<f4" | "<f8" | "<i4" | "<i8" | "|u1" | "|b1" | "<u2" | "<i2";

export type TypedArray =
  | Float32Array
  | Float64Array
  | Int32Array
  | BigInt64Array
  | Uint8Array
  | Uint16Array
  | Int16Array;

export interface NpyArray {
  dtype: DType;
  shape: number[];
  data: TypedArray;
}

const MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]; // \x93NUMPY

const ITEM_SIZE: Record<DType, number> = {
  "<f4": 4,
  "<f8": 8,
  "<i4": 4,
  "<i8": 8,
  "|u1": 1,
  "|b1": 1,
  "<u2": 2,
  "<i2": 2,
};

function normalizeDescr(descr: string): DType {
  // numpy writes "<u1" or "|u1" for bytes depending on version, and "=" for native order.
  let d = descr;
  if (d.length === 3 && (d[0] === "=" || d[0] === "<" || d[0] === "|")) {
    const kind = d.slice(1);
    if (kind === "u1" || kind === "b1" || kind === "i1") d = "|" + kind;
    else d = "<" + kind;
  }
  if (d.startsWith(">")) throw new Error(`big-endian dtype ${descr} is not supported`);
  if (!(d in ITEM_SIZE)) throw new Error(`unsupported dtype ${descr}`);
  return d as DType;
}

// The header is a Python dict literal. Parse the three known keys directly.
function parseHeader(text: string): { descr: string; fortran: boolean; shape: number[] } {
  const descr = /'descr'\s*:\s*'([^']+)'/.exec(text);
  const fortran = /'fortran_order'\s*:\s*(True|False)/.exec(text);
  const shape = /'shape'\s*:\s*\(([^)]*)\)/.exec(text);
  if (!descr || !fortran || !shape) throw new Error(`malformed npy header: ${text.trim()}`);
  const dims = shape[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => {
      const n = Number(s.replace(/L$/, ""));
      if (!Number.isInteger(n) || n < 0) throw new Error(`bad shape entry ${s}`);
      return n;
    });
  return { descr: descr[1], fortran: fortran[1] === "True", shape: dims };
}

export function product(shape: readonly number[]): number {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

export function parseNpy(input: ArrayBuffer | Uint8Array): NpyArray {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  for (let i = 0; i < MAGIC.length; i++) {
    if (bytes[i] !== MAGIC[i]) throw new Error("not a .npy file (bad magic)");
  }
  const major = bytes[6];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerLen: number;
  let offset: number;
  if (major === 1) {
    headerLen = view.getUint16(8, true);
    offset = 10;
  } else if (major === 2 || major === 3) {
    headerLen = view.getUint32(8, true);
    offset = 12;
  } else {
    throw new Error(`unsupported .npy version ${major}`);
  }
  const headerBytes = bytes.subarray(offset, offset + headerLen);
  const decoder = new TextDecoder(major === 3 ? "utf-8" : "latin1");
  const header = parseHeader(decoder.decode(headerBytes));
  if (header.fortran) throw new Error("fortran_order arrays are not supported");
  const dtype = normalizeDescr(header.descr);
  const count = product(header.shape);
  const start = offset + headerLen;
  const nbytes = count * ITEM_SIZE[dtype];
  if (start + nbytes > bytes.byteLength) throw new Error("truncated .npy data");
  // Copy into a fresh, aligned buffer so typed array views are always valid.
  const buf = bytes.slice(start, start + nbytes).buffer;
  return { dtype, shape: header.shape, data: makeTyped(dtype, buf) };
}

function makeTyped(dtype: DType, buf: ArrayBuffer): TypedArray {
  switch (dtype) {
    case "<f4":
      return new Float32Array(buf);
    case "<f8":
      return new Float64Array(buf);
    case "<i4":
      return new Int32Array(buf);
    case "<i8":
      return new BigInt64Array(buf);
    case "|u1":
    case "|b1":
      return new Uint8Array(buf);
    case "<u2":
      return new Uint16Array(buf);
    case "<i2":
      return new Int16Array(buf);
  }
}

// Convert any numeric typed array to plain numbers (int64 goes through Number).
export function toNumbers(data: TypedArray): Float64Array {
  if (data instanceof Float64Array) return data;
  const out = new Float64Array(data.length);
  if (data instanceof BigInt64Array) {
    for (let i = 0; i < data.length; i++) out[i] = Number(data[i]);
  } else {
    out.set(data);
  }
  return out;
}
