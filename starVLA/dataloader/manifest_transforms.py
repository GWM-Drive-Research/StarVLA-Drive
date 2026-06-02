"""Small data transforms for manifest-backed driving samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from starVLA.canonical import CameraFrame, CanonicalDrivingWindow, DrivingSchemaError


def resolve_data_path(path: str | Path, *, root: str | Path | None = None) -> Path:
    """Resolve a possibly relative artifact path against an optional root."""
    data_path = Path(path)
    if data_path.is_absolute() or root is None:
        return data_path
    return Path(root) / data_path


def load_camera_image(camera: CameraFrame, *, image_root: str | Path | None = None) -> Image.Image:
    """Load one canonical camera frame as an RGB PIL image."""
    if camera.image is not None:
        return Image.fromarray(np.asarray(camera.image, dtype=np.uint8), mode="RGB")
    if camera.image_path is None:
        raise DrivingSchemaError(f"camera {camera.name} has no image data or image_path")

    image_path = resolve_data_path(camera.image_path, root=image_root)
    if not image_path.exists():
        raise FileNotFoundError(f"Camera image not found for {camera.name}: {image_path}")
    return Image.open(image_path).convert("RGB")


def resize_image(image: Image.Image, image_size: tuple[int, int] | None) -> Image.Image:
    """Resize image when requested, preserving the existing image otherwise."""
    if image_size is None:
        return image
    return image.resize(image_size, Image.BILINEAR)


def pack_ego_state(window: CanonicalDrivingWindow) -> np.ndarray:
    """Pack ego kinematics into the small state vector expected by StarVLA."""
    return np.asarray(
        [[window.ego.velocity_mps, window.ego.acceleration_mps2, window.ego.yaw_rate_rps]],
        dtype=np.float32,
    )


def json_safe(value: Any) -> Any:
    """Convert numpy-heavy records into JSON-safe values for statistics files."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [json_safe(item) for item in value]
    return value
