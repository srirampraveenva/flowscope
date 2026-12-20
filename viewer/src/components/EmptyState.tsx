import { ExamplePicker } from "./ExamplePicker";

export function EmptyState({ loading }: { loading: boolean }) {
  if (loading) return <section className="empty-state">Looking for a flowscope server...</section>;
  return (
    <section className="empty-state">
      <h1>No trace loaded</h1>
      <ExamplePicker />
      <p>
        Drop a <code>.fscope</code> file anywhere on this page, or use <strong>Open file</strong> above.
      </p>
      <p>To make one and view it with the live server:</p>
      <pre>
        <code>{"flowscope demo\nflowscope serve flowscope-demo.fscope"}</code>
      </pre>
      <p>
        A static copy of this viewer can also load a trace from a URL with <code>?trace=URL</code>.
      </p>
    </section>
  );
}
