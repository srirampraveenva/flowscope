import { useEffect, useRef } from "react";

interface Props {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  size: number;
  title?: string;
  selected?: boolean;
  onClick?: () => void;
}

/** One small image drawn at native resolution and scaled up with pixelated rendering. */
export function ImageCell({ rgba, width, height, size, title, selected, onClick }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = width;
    c.height = height;
    c.getContext("2d")?.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  }, [rgba, width, height]);
  const h = Math.round((size * height) / width);
  return (
    <canvas
      ref={ref}
      className={selected ? "cell selected" : "cell"}
      style={{ width: size, height: h }}
      title={title}
      onClick={onClick}
    />
  );
}
