import { describe, expect, it } from "vitest";
import { parseExampleIndex, traceSearch } from "../src/examples";

describe("parseExampleIndex", () => {
  it("resolves files against the index directory", () => {
    const data = [
      { file: "glyphs.fscope", title: "Glyphs", description: "8 images" },
      { file: "points.fscope" },
    ];
    expect(parseExampleIndex(data, "./examples/index.json")).toEqual([
      { url: "./examples/glyphs.fscope", title: "Glyphs", description: "8 images" },
      { url: "./examples/points.fscope", title: "points.fscope", description: "" },
    ]);
  });

  it("keeps absolute URLs and paths", () => {
    const data = [{ file: "https://example.org/a.fscope" }, { file: "/data/b.fscope" }];
    expect(parseExampleIndex(data).map((e) => e.url)).toEqual(["https://example.org/a.fscope", "/data/b.fscope"]);
  });

  it("drops invalid entries and non-array input", () => {
    expect(parseExampleIndex([null, 3, { title: "no file" }, { file: "" }, { file: 5 }])).toEqual([]);
    expect(parseExampleIndex({ file: "a.fscope" })).toEqual([]);
    expect(parseExampleIndex(null)).toEqual([]);
  });
});

describe("traceSearch", () => {
  it("sets trace with readable slashes and keeps other params", () => {
    expect(traceSearch("", "./examples/glyphs.fscope")).toBe("?trace=examples/glyphs.fscope");
    expect(traceSearch("?a=1&trace=old", "examples/b.fscope")).toBe("?a=1&trace=examples/b.fscope");
    expect(traceSearch("", "https://x.org/a b.fscope")).toBe("?trace=https%3A//x.org/a+b.fscope");
  });
});
