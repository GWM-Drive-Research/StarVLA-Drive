"""Render a simple camera and trajectory preview for a canonical window."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from starVLA.canonical import read_window


def render_window_preview(
    window_path: str | Path,
    output_path: str | Path,
    *,
    image_root: str | Path | None = None,
) -> Path:
    window = read_window(window_path)
    camera = window.cameras[0]
    root = Path(image_root) if image_root is not None else Path(window_path).parent.parent
    if camera.image is not None:
        image = Image.fromarray(np.asarray(camera.image, dtype=np.uint8), mode="RGB")
    elif camera.image_path is not None:
        image = Image.open(root / camera.image_path).convert("RGB")
    else:
        raise ValueError("window has no renderable camera")

    canvas = image.resize((320, 180), Image.BILINEAR)
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    origin = (width // 2, height - 16)
    scale = 10.0
    points = []
    for x, y in window.target.values[window.target.mask, :2]:
        points.append((origin[0] + float(y) * scale, origin[1] - float(x) * scale))
    if len(points) >= 2:
        draw.line(points, fill=(255, 64, 64), width=3)
    for point in points:
        draw.ellipse((point[0] - 2, point[1] - 2, point[0] + 2, point[1] + 2), fill=(255, 255, 255))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a canonical window preview.")
    parser.add_argument("window_path")
    parser.add_argument("output_path")
    parser.add_argument("--image-root", default=None)
    args = parser.parse_args(argv)
    render_window_preview(args.window_path, args.output_path, image_root=args.image_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
