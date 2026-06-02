"""Build StarVLA canonical manifests from Waymo E2E TFRecord shards.

The builder uses StarVLA's standard-library TFRecord framing reader plus the
Waymo E2E proto message. It intentionally does not require TensorFlow. This is
the smallest useful DWC gate between "the shard is mounted" and "the shard can
feed a StarVLA trajectory trainer".
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from starVLA.adapters.waymo_e2e_adapter import WaymoE2EAdapterConfig, write_manifest_from_waymo_e2e_records
from starVLA.tools.probe_tfrecord import iter_tfrecord_payloads

FrameParser = Callable[[bytes], Any]

_CAMERA_NAMES = {
    1: "front",
    2: "front_left",
    3: "front_right",
    4: "side_left",
    5: "side_right",
}
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_id(value: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", value.strip()).strip("_")
    return cleaned or "unknown"


def _state_values(states: Any, field_name: str) -> list[float]:
    values = getattr(states, field_name, ())
    return [float(value) for value in values]


def _state_xy(states: Any) -> tuple[list[float], list[float]]:
    return _state_values(states, "pos_x"), _state_values(states, "pos_y")


def _norm_at(states: Any, x_name: str, y_name: str, index: int) -> float | None:
    xs = _state_values(states, x_name)
    ys = _state_values(states, y_name)
    if index >= len(xs) or index >= len(ys):
        return None
    return math.hypot(xs[index], ys[index])


def _heading_from_points(xs: Sequence[float], ys: Sequence[float], index: int) -> float:
    if index == 0:
        dx = xs[0]
        dy = ys[0]
    else:
        dx = xs[index] - xs[index - 1]
        dy = ys[index] - ys[index - 1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return math.atan2(dy, dx)


def _speed_from_points(xs: Sequence[float], ys: Sequence[float], index: int, dt_s: float) -> float:
    if index == 0:
        dx = xs[0]
        dy = ys[0]
    else:
        dx = xs[index] - xs[index - 1]
        dy = ys[index] - ys[index - 1]
    return math.hypot(dx, dy) / dt_s


def _future_trajectory_from_states(
    states: Any,
    *,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
) -> list[list[float]]:
    xs, ys = _state_xy(states)
    steps = min(action_horizon, len(xs), len(ys))
    rows: list[list[float]] = []
    for index in range(steps):
        speed = _norm_at(states, "vel_x", "vel_y", index)
        accel = _norm_at(states, "accel_x", "accel_y", index)
        base = [
            xs[index],
            ys[index],
            _heading_from_points(xs, ys, index),
            speed if speed is not None else _speed_from_points(xs, ys, index, action_dt_s),
            accel if accel is not None else 0.0,
            1.0,
        ]
        if action_dim <= len(base):
            rows.append(base[:action_dim])
        else:
            rows.append(base + [0.0] * (action_dim - len(base)))
    return rows


def _ego_history_from_states(states: Any | None) -> list[list[float]] | None:
    if states is None:
        return None
    xs, ys = _state_xy(states)
    steps = min(len(xs), len(ys))
    if steps == 0:
        return None
    return [[xs[index], ys[index], _heading_from_points(xs, ys, index)] for index in range(steps)]


def _last_state_norm(states: Any | None, x_name: str, y_name: str) -> float:
    if states is None:
        return 0.0
    xs = _state_values(states, x_name)
    ys = _state_values(states, y_name)
    if not xs or not ys:
        return 0.0
    return math.hypot(xs[-1], ys[-1])


def _camera_id(image: Any) -> int:
    try:
        return int(image.name)
    except (AttributeError, TypeError, ValueError):
        return 0


def _camera_name(camera_id: int) -> str:
    return _CAMERA_NAMES.get(camera_id, f"camera_{camera_id}")


def _image_payload(image: Any) -> bytes:
    payload = getattr(image, "image", None)
    if payload is None:
        payload = getattr(image, "image_bytes", b"")
    return bytes(payload)


def _image_extension(payload: bytes) -> str:
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    return ".jpg"


def _select_camera(images: Sequence[Any], preferred_camera_id: int | None) -> Any | None:
    image_list = list(images)
    if not image_list:
        return None
    if preferred_camera_id is not None:
        for image in image_list:
            if _camera_id(image) == preferred_camera_id:
                return image
    return image_list[0]


def _load_e2ed_frame_parser(sdk_path: str | Path | None = None) -> FrameParser:
    if sdk_path is not None:
        sdk = str(Path(sdk_path))
        if sdk not in sys.path:
            sys.path.insert(0, sdk)
    try:
        from waymo_open_dataset.protos import end_to_end_driving_data_pb2
    except Exception as exc:  # pragma: no cover - exercised when SDK is absent in user environments.
        raise RuntimeError(
            "Waymo E2E proto import failed. Install waymo-open-dataset or pass --sdk-path pointing "
            "to a directory containing waymo_open_dataset/protos/end_to_end_driving_data_pb2.py."
        ) from exc

    def parse(payload: bytes) -> Any:
        frame = end_to_end_driving_data_pb2.E2EDFrame()
        frame.ParseFromString(payload)
        return frame

    return parse


def _record_from_e2ed_frame(
    e2ed_frame: Any,
    *,
    output_dir: Path,
    source_tfrecord: Path,
    record_index: int,
    split: str,
    preferred_camera_id: int | None,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
    overwrite: bool,
) -> dict[str, Any] | None:
    frame = getattr(e2ed_frame, "frame", None)
    future_states = getattr(e2ed_frame, "future_states", None)
    if frame is None or future_states is None:
        return None

    images = list(getattr(frame, "images", ()))
    image = _select_camera(images, preferred_camera_id)
    trajectory = _future_trajectory_from_states(
        future_states,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )
    if image is None or not trajectory:
        return None

    payload = _image_payload(image)
    if not payload:
        return None

    context = getattr(getattr(frame, "context", None), "name", "") or "unknown_context"
    timestamp_micros = int(getattr(frame, "timestamp_micros", 0))
    safe_context = _safe_id(str(context))
    sample_id = f"{safe_context}_{timestamp_micros}_{record_index:06d}"
    camera_id = _camera_id(image)
    camera_name = _camera_name(camera_id)
    rel_image_path = f"images/{sample_id}_{camera_name}{_image_extension(payload)}"
    image_path = output_dir / rel_image_path
    if image_path.exists() and not overwrite:
        raise FileExistsError(f"Waymo E2E image already exists: {image_path}")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(payload)

    past_states = getattr(e2ed_frame, "past_states", None)
    route = [[0.0, 0.0], [trajectory[-1][0], trajectory[-1][1]]]
    record: dict[str, Any] = {
        "dataset": "waymo_e2e",
        "split": split,
        "scene_id": str(context),
        "sample_id": sample_id,
        "timestamp_ns": timestamp_micros * 1000,
        "camera_paths": {camera_name: rel_image_path},
        "ego_pose_xy_yaw": [0.0, 0.0, 0.0],
        "ego_frame": "ego",
        "velocity_mps": _last_state_norm(past_states, "vel_x", "vel_y"),
        "acceleration_mps2": _last_state_norm(past_states, "accel_x", "accel_y"),
        "yaw_rate_rps": 0.0,
        "future_trajectory": trajectory,
        "action_mask": [True] * len(trajectory),
        "target_frame": "ego",
        "action_dt_s": action_dt_s,
        "command": "follow the route",
        "route_polyline_xy": route,
        "ego_history_xy_yaw": _ego_history_from_states(past_states),
        "metadata": {
            "source_adapter": "waymo_e2e_tfrecord",
            "source_tfrecord": source_tfrecord.name,
            "record_index": record_index,
            "context_name": str(context),
            "waymo_camera_id": camera_id,
            "num_images": len(images),
            "future_steps_available": len(_state_values(future_states, "pos_x")),
            "past_steps_available": len(_state_values(past_states, "pos_x")) if past_states is not None else 0,
        },
    }
    return {key: value for key, value in record.items() if value is not None}


def build_waymo_e2e_manifest(
    tfrecord: str | Path,
    output_dir: str | Path,
    *,
    split: str = "mini_train",
    preferred_camera_id: int | None = 1,
    action_horizon: int = 3,
    action_dim: int = 6,
    action_dt_s: float = 0.5,
    limit: int = 4,
    overwrite: bool = False,
    sdk_path: str | Path | None = None,
    frame_parser: FrameParser | None = None,
) -> int:
    """Convert one Waymo E2E TFRecord shard into a StarVLA manifest."""

    if action_horizon <= 0 or action_dim <= 0 or action_dt_s <= 0 or limit <= 0:
        raise ValueError("action_horizon, action_dim, action_dt_s, and limit must be positive")
    if preferred_camera_id is not None and preferred_camera_id < 0:
        raise ValueError("preferred_camera_id must be non-negative when provided")

    source_path = Path(tfrecord)
    output = Path(output_dir)
    manifest_path = output / "manifest.jsonl"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {manifest_path}")

    parse = frame_parser or _load_e2ed_frame_parser(sdk_path)
    records: list[dict[str, Any]] = []
    for record_index, payload in enumerate(iter_tfrecord_payloads(source_path)):
        if len(records) >= limit:
            break
        row = _record_from_e2ed_frame(
            parse(payload),
            output_dir=output,
            source_tfrecord=source_path,
            record_index=record_index,
            split=split,
            preferred_camera_id=preferred_camera_id,
            action_horizon=action_horizon,
            action_dim=action_dim,
            action_dt_s=action_dt_s,
            overwrite=overwrite,
        )
        if row is not None:
            records.append(row)

    if not records:
        raise ValueError(f"No trainable Waymo E2E windows found in {source_path}")

    config = WaymoE2EAdapterConfig(
        split=split,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )
    return write_manifest_from_waymo_e2e_records(records, output, config, overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from a Waymo E2E TFRecord shard.")
    parser.add_argument("--tfrecord", required=True, help="Waymo E2E TFRecord shard.")
    parser.add_argument("--output-dir", required=True, help="Output directory for images, windows, and manifest.jsonl.")
    parser.add_argument("--split", default="mini_train")
    parser.add_argument("--preferred-camera-id", type=int, default=1, help="Waymo camera id to export first.")
    parser.add_argument("--action-horizon", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--action-dt-s", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sdk-path", help="Optional directory that contains the waymo_open_dataset package.")
    args = parser.parse_args(argv)
    count = build_waymo_e2e_manifest(
        args.tfrecord,
        args.output_dir,
        split=args.split,
        preferred_camera_id=args.preferred_camera_id,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        action_dt_s=args.action_dt_s,
        limit=args.limit,
        overwrite=args.overwrite,
        sdk_path=args.sdk_path,
    )
    print(f"Wrote {count} Waymo E2E windows to {Path(args.output_dir) / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
