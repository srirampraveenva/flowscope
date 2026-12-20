# flowscope viewer

The web app that `flowscope serve` opens. It is built with Vite, React and TypeScript, and the production bundle is written to `src/flowscope/_viewer`, where the Python package serves it from.

```
npm install
npm run dev        # dev server on http://localhost:5173, proxies /api to 127.0.0.1:8765
npm run build      # typecheck, then write the bundle to ../src/flowscope/_viewer
npm test           # unit tests for the npy, .fscope and diagnostics code
```

For live features during development, start the Python server on its default port in another terminal (`flowscope serve --no-browser`) and open the dev server.

The bundle uses relative paths, so a static copy can be hosted anywhere, for example on GitHub Pages. A static copy loads a trace from a URL with `?trace=URL` or from a file opened in the page.

To rebuild the test fixtures in `test/fixtures`, run `make_fixtures.py` there from the repository root with the flowscope venv active.
