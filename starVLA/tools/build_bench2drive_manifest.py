"""Build StarVLA canonical manifests from Bench2Drive route archives.

The builder reads one Bench2Drive route ``.tar.gz`` archive, extracts selected
front-camera frames, converts future ego poses into ego-frame trajectory targets,
and writes the native StarVLA ``CanonicalDrivingWindow + manifest`` artifacts.
It has no dependency on CARLA or the Bench2Drive runtime, so it can run as a
small DWC/CI smoke before larger closed-loop evaluation jobs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from starVLA.adapters.bench2drive_adapter import Bench2DriveAdapterConfig, write_manifest_from_bench2drive_records
from starVLA.canonical.coordinates import world_to_ego_points, world_to_ego_poses

_ANNO_RE = re.compile(r"/anno/(?P<frame>\d{5})\.json\.gz$")


def _route_name_from_archive(archive_path: Path) -> str:
    name = archive_path.name
    for suffix in (".tar.gz", ".tgz", ".tar"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return archive_path.stem


def _member_key(member: tarfile.TarInfo) -> str:
    return member.name.lstrip("./")


def _archive_members(tar: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    return {_member_key(member): member for member in tar.getmembers() if member.isfile()}


def _read_json_gz(tar: tarfile.TarFile, member: tarfile.TarInfo) -> dict[str, Any]:
    handle = tar.extractfile(member)
    if handle is None:
        raise FileNotFoundError(member.name)
    payload = gzip.decompress(handle.read()).decode("utf-8")
    row = json.loads(payload)
    if not isinstance(row, dict):
        raise ValueError(f"Bench2Drive annotation must be a JSON object: {member.name}")
    return row


def _copy_member(tar: tarfile.TarFile, member: tarfile.TarInfo, output_path: Path) -> None:
    handle = tar.extractfile(member)
    if handle is None:
        raise FileNotFoundError(member.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as dst:
        shutil.copyfileobj(handle, dst)


def _acceleration_scalar(value: Any) -> float:
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, list | tuple) and value:
        return float(math.sqrt(sum(float(item) ** 2 for item in value)))
    return 0.0


def _pose_xy_yaw(anno: dict[str, Any]) -> np.ndarray:
    return np.asarray([float(anno["x"]), float(anno["y"]), float(anno["theta"])], dtype=np.float32)


def _future_trajectory(
    current: dict[str, Any],
    future_annos: list[dict[str, Any]],
    *,
    action_dim: int,
) -> list[list[float]]:
    current_pose = _pose_xy_yaw(current)
    future_poses = np.stack([_pose_xy_yaw(anno) for anno in future_annos])
    future_ego = world_to_ego_poses(future_poses, current_pose)
    rows: list[list[float]] = []
    for pose, anno in zip(future_ego, future_annos, strict=True):
        base = [
            float(pose[0]),
            float(pose[1]),
            float(pose[2]),
            float(anno.get("speed", 0.0)),
            _acceleration_scalar(anno.get("acceleration", 0.0)),
            1.0,
        ]
        if action_dim <= len(base):
            rows.append(base[:action_dim])
        else:
            rows.append(base + [0.0] * (action_dim - len(base)))
    return rows


def _route_polyline(current: dict[str, Any]) -> list[list[float]] | None:
    if "x_target" not in current or "y_target" not in current:
        return None
    current_pose = _pose_xy_yaw(current)
    route = world_to_ego_points(
        np.asarray([[float(current["x_target"]), float(current["y_target"])]], dtype=np.float32),
        current_pose,
    )[0]
    return [[0.0, 0.0], [float(route[0]), float(route[1])]]


def _frame_index_by_anno(members: dict[str, tarfile.TarInfo], route_name: str) -> dict[int, tarfile.TarInfo]:
    prefix = f"{route_name}/anno/"
    frames: dict[int, tarfile.TarInfo] = {}
    for key, member in members.items():
        if not key.startswith(prefix):
            continue
        match = _ANNO_RE.search(f"/{key}")
        if match:
            frames[int(match.group("frame"))] = member
    return frames


def _camera_member(
    members: dict[str, tarfile.TarInfo],
    route_name: str,
    camera_folder: str,
    frame: int,
) -> tarfile.TarInfo | None:
    return members.get(f"{route_name}/camera/{camera_folder}/{frame:05d}.jpg")


def _record_from_anchor(
    *,
    tar: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
    annos_by_frame: dict[int, dict[str, Any]],
    archive_path: Path,
    output_dir: Path,
    route_name: str,
    anchor: int,
    camera_folder: str,
    camera_name: str,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
) -> dict[str, Any] | None:
    camera = _camera_member(members, route_name, camera_folder, anchor)
    future_frames = [anchor + step for step in range(1, action_horizon + 1)]
    if camera is None or anchor not in annos_by_frame or any(frame not in annos_by_frame for frame in future_frames):
        return None

    rel_image_path = f"images/{camera_name}_{anchor:05d}.jpg"
    _copy_member(tar, camera, output_dir / rel_image_path)
    current = annos_by_frame[anchor]
    command = current.get("command_near", current.get("next_command", ""))
    return {
        "scene_id": route_name,
        "sample_id": f"{route_name}_{anchor:05d}",
        "timestamp_ns": round(anchor * action_dt_s * 1_000_000_000),
        "camera_paths": {camera_name: rel_image_path},
        "ego_pose_xy_yaw": _pose_xy_yaw(current).tolist(),
        "velocity_mps": float(current.get("speed", 0.0)),
        "acceleration_mps2": _acceleration_scalar(current.get("acceleration", 0.0)),
        "yaw_rate_rps": 0.0,
        "future_trajectory": _future_trajectory(
            current,
            [annos_by_frame[frame] for frame in future_frames],
            action_dim=action_dim,
        ),
        "target_frame": "ego",
        "action_dt_s": action_dt_s,
        "command": f"bench2drive_command_{command}",
        "route_polyline_xy": _route_polyline(current),
        "metadata": {
            "source_adapter": "bench2drive_archive",
            "source_archive": archive_path.name,
            "route": route_name,
            "anchor_frame": anchor,
            "camera_folder": camera_folder,
            "command_near": current.get("command_near"),
            "command_far": current.get("command_far"),
            "next_command": current.get("next_command"),
        },
    }


def build_bench2drive_manifest(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    split: str = "mini_train",
    camera_folder: str = "rgb_front",
    camera_name: str = "front",
    action_horizon: int = 3,
    action_dim: int = 6,
    action_dt_s: float = 0.5,
    limit: int = 4,
    overwrite: bool = False,
) -> int:
    """Convert one Bench2Drive route archive into a StarVLA manifest."""
    if action_horizon <= 0 or action_dim <= 0 or action_dt_s <= 0 or limit <= 0:
        raise ValueError("action_horizon, action_dim, action_dt_s, and limit must be positive")
    if not camera_folder.strip() or not camera_name.strip():
        raise ValueError("camera_folder and camera_name must be non-empty")

    archive = Path(archive_path)
    output = Path(output_dir)
    route_name = _route_name_from_archive(archive)
    with tarfile.open(archive, "r:*") as tar:
        members = _archive_members(tar)
        anno_members = _frame_index_by_anno(members, route_name)
        annos_by_frame = {frame: _read_json_gz(tar, member) for frame, member in anno_members.items()}
        rows: list[dict[str, Any]] = []
        for anchor in sorted(anno_members):
            if len(rows) >= limit:
                break
            row = _record_from_anchor(
                tar=tar,
                members=members,
                annos_by_frame=annos_by_frame,
                archive_path=archive,
                output_dir=output,
                route_name=route_name,
                anchor=anchor,
                camera_folder=camera_folder,
                camera_name=camera_name,
                action_horizon=action_horizon,
                action_dim=action_dim,
                action_dt_s=action_dt_s,
            )
            if row is not None:
                rows.append(row)

    config = Bench2DriveAdapterConfig(
        split=split,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )
    return write_manifest_from_bench2drive_records(rows, output, config, overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from a Bench2Drive route archive.")
    parser.add_argument("--archive", required=True, help="Bench2Drive route .tar.gz/.tgz archive.")
    parser.add_argument("--output-dir", required=True, help="Output directory for windows and manifest.jsonl.")
    parser.add_argument("--split", default="mini_train")
    parser.add_argument("--camera-folder", default="rgb_front")
    parser.add_argument("--camera-name", default="front")
    parser.add_argument("--action-horizon", type=int, default=3)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--action-dt-s", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    count = build_bench2drive_manifest(
        args.archive,
        args.output_dir,
        split=args.split,
        camera_folder=args.camera_folder,
        camera_name=args.camera_name,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        action_dt_s=args.action_dt_s,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(f"Wrote {count} Bench2Drive windows to {Path(args.output_dir) / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
