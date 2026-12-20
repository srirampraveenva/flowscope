import { readFileSync } from "node:fs";
import { zipSync } from "fflate";
import { describe, expect, it } from "vitest";
import { nearestStep, parseFscope, parseManifest, stateAt, x1HatAt, type Run } from "../src/lib/fscope";

const fixture = (name: string) => new URL(`./fixtures/${name}`, import.meta.url);
const bytes = new Uint8Array(readFileSync(fixture("runs.fscope")));
const expected = JSON.parse(readFileSync(fixture("expected.json"), "utf-8"));

function byName(runs: Run[], name: string): Run {
  const r = runs.find((x) => x.name === name);
  if (!r) throw new Error(`no run ${name}`);
  return r;
}

describe("parseFscope", () => {
  const file = parseFscope(bytes);

  it("reads every run in saved order", () => {
    expect(file.runs.map((r) => r.name)).toEqual(["heun", "euler", "reference", "other", "image", "image@3", "rgb"]);
    expect(file.manifest.version).toBe(1);
  });

  it("builds a points run with stages and extras", () => {
    const heun = byName(file.runs, "heun");
    expect(heun.steps).toBe(6);
    expect(heun.batch).toBe(5);
    expect(heun.sampleShape).toEqual([2]);
    expect(heun.xs).toBeInstanceOf(Float64Array);
    expect(heun.xs.length).toBe(7 * 5 * 2);
    expect(heun.ts[0]).toBe(0);
    expect(heun.ts[6]).toBe(1);
    expect(heun.totalNfe).toBe(12);
    expect(heun.stagesPerStep).toBe(2);
    expect(heun.stageTs?.length).toBe(12);
    expect(heun.stageVs?.length).toBe(6 * 2 * 5 * 2);
    expect(heun.extras.x1_norm.shape).toEqual([6, 5]);
    expect(heun.meta.solver).toBe("heun");
    expect(heun.meta.data_kind).toBe("points");
  });

  it("builds image runs in float32 with parent metadata", () => {
    const img = byName(file.runs, "image");
    expect(img.xs).toBeInstanceOf(Float32Array);
    expect(img.sampleShape).toEqual([16, 16]);
    expect(img.stageTs).toBeUndefined();
    const branch = byName(file.runs, "image@3");
    expect(branch.meta.parent).toBe("image");
    expect(branch.meta.branched_from_step).toBe(3);
    expect(byName(file.runs, "rgb").sampleShape).toEqual([3, 8, 8]);
  });

  it("indexes states and predicted endpoints", () => {
    const run = byName(file.runs, "euler");
    const k = run.steps - 1;
    const want = expected.euler.x1_hat_last as number[];
    const got = Array.from(x1HatAt(run, k, 0));
    got.forEach((v, i) => expect(v).toBeCloseTo(want[i], 10));
    expect(stateAt(run, run.steps, 4).length).toBe(2);
    expect(nearestStep(run, 0.33)).toBe(3);
    expect(nearestStep(run, 1)).toBe(run.steps);
  });

  it("rejects shapes that disagree with the manifest", async () => {
    const { unzipSync } = await import("fflate");
    const files = unzipSync(bytes);
    expect(parseManifest(files).runs.euler.num_steps).toBe(10);
    // Drop a member and expect a clear error.
    const broken = { ...files };
    delete broken["euler/vs.npy"];
    expect(() => parseFscope(zipSync(broken))).toThrow(/euler: member vs missing/);
    const swapped = { ...files, "euler/vs.npy": files["heun/vs.npy"] };
    expect(() => parseFscope(zipSync(swapped))).toThrow(/run euler: vs has shape/);
  });

  it("rejects non-trace input", () => {
    expect(() => parseFscope(new Uint8Array([1, 2, 3]))).toThrow(/not a .fscope file/);
    expect(() => parseFscope(zipSync({ "a.npy": new Uint8Array(4) }))).toThrow(/manifest missing/);
  });
});
