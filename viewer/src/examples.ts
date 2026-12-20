// Example traces shipped next to a static build in examples/index.json.

import type { Dispatch } from "react";
import { fetchTrace } from "./lib/fscope";
import { addFileRuns } from "./loader";
import type { Action } from "./store";

export const EXAMPLES_INDEX = "./examples/index.json";

export interface Example {
  /** Trace URL, relative to the page. */
  url: string;
  title: string;
  description: string;
}

/**
 * Validate the parsed index.json and resolve each file against the index URL.
 * Entries without a string `file` are dropped. Anything other than an array
 * gives an empty list.
 */
export function parseExampleIndex(data: unknown, indexUrl: string = EXAMPLES_INDEX): Example[] {
  if (!Array.isArray(data)) return [];
  const dir = indexUrl.slice(0, indexUrl.lastIndexOf("/") + 1);
  const out: Example[] = [];
  for (const entry of data) {
    if (!entry || typeof entry !== "object") continue;
    const { file, title, description } = entry as Record<string, unknown>;
    if (typeof file !== "string" || file === "") continue;
    out.push({
      url: /^[a-z]+:|^\//i.test(file) ? file : dir + file,
      title: typeof title === "string" && title ? title : file,
      description: typeof description === "string" ? description : "",
    });
  }
  return out;
}

/** The examples next to the page, or an empty list when there is no index. */
export async function fetchExamples(signal?: AbortSignal): Promise<Example[]> {
  try {
    const res = await fetch(EXAMPLES_INDEX, { signal });
    if (!res.ok) return [];
    return parseExampleIndex(await res.json());
  } catch {
    return [];
  }
}

/** Query string with ?trace= set to url, keeping "/" unescaped so the address stays readable. */
export function traceSearch(search: string, url: string): string {
  const params = new URLSearchParams(search);
  params.set("trace", url.replace(/^\.\//, ""));
  return "?" + params.toString().replace(/%2F/gi, "/");
}

/** Load an example and put its URL in ?trace= so the page can be shared or reloaded. */
export async function loadExample(dispatch: Dispatch<Action>, example: Example, existing: string[]): Promise<void> {
  try {
    const file = await fetchTrace(example.url);
    addFileRuns(dispatch, file.runs, existing);
    window.history.replaceState(null, "", traceSearch(window.location.search, example.url) + window.location.hash);
  } catch (err) {
    dispatch({ type: "loadError", error: (err as Error).message });
  }
}
