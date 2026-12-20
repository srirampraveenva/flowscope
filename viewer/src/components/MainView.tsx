import { useStore } from "../context";
import { dataKind } from "../lib/datakind";
import { activeRun } from "../store";
import { PointsView } from "./PointsView";
import { ImageView } from "./ImageView";
import { VectorView } from "./VectorView";

export function MainView() {
  const { state } = useStore();
  const run = activeRun(state);
  if (!run) return null;
  const kind = dataKind(run);
  return (
    <section className="panel main-view">
      {kind === "points" && <PointsView />}
      {kind === "image" && <ImageView />}
      {kind === "vector" && <VectorView />}
    </section>
  );
}
