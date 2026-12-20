// Minimal declarations for the Node APIs used by the tests, so the project
// does not need @types/node.
declare module "node:fs" {
  export function readFileSync(path: string | URL): Uint8Array;
  export function readFileSync(path: string | URL, encoding: "utf-8"): string;
}
