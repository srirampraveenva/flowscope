# flowscope viewer

Web app served by `flowscope serve`. Vite + React + TypeScript. Builds into `src/flowscope/_viewer`, where the Python package serves it from.

```
npm install
npm run dev        # dev server on http://localhost:5173, sends /api to 127.0.0.1:8765
npm run build      # typecheck, then build into ../src/flowscope/_viewer
npm test           # unit tests for the npy, .fscope and diagnostics code
```

For live features during development, run `flowscope serve --no-browser` in another terminal and open the dev server.

The build uses relative paths, so a static copy works from any host, GitHub Pages included. A static copy can open a trace from a URL with `?trace=URL`, or from a file picked in the page.

The test fixtures in `test/fixtures` come from `make_fixtures.py`. To rebuild them, run it from the repository root with the flowscope venv active.
