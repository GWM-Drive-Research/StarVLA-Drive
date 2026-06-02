"""Manifest-backed StarVLA-Drive dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from starVLA.canonical import (
    CanonicalDrivingWindow,
    DrivingSchemaError,
    FutureAgentTrajectory,
    ManifestRecord,
    read_manifest,
    read_window,
)
from starVLA.dataloader.manifest_collate import collate_driving_samples
from starVLA.dataloader.manifest_stats import compute_action_statistics
from starVLA.dataloader.manifest_transforms import json_safe, load_camera_image, pack_ego_state, resize_image


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        try:
            return config.get(key, default)
        except TypeError:
            pass
    return getattr(config, key, default)


def _normalize_image_size(image_size: Any) -> tuple[int, int] | None:
    if image_size is None:
        return None
    if isinstance(image_size, int):
        return (image_size, image_size)
    if isinstance(image_size, Sequence) and len(image_size) == 2:
        width, height = image_size
        return (int(width), int(height))
    if not isinstance(image_size, (str, bytes)) and hasattr(image_size, "__iter__") and hasattr(image_size, "__len__"):
        values = list(image_size)
        if len(values) == 2:
            width, height = values
            return (int(width), int(height))
    raise DrivingSchemaError(f"image_size must be an int or [width, height], got {image_size!r}")


def _resolve_record_window_path(record: ManifestRecord, manifest_path: Path, window_root: Path | None) -> Path:
    if record.window_path is None:
        raise DrivingSchemaError(f"manifest record {record.sample_id} is missing window_path")
    raw_path = Path(record.window_path)
    if raw_path.is_absolute():
        return raw_path
    return (window_root or manifest_path.parent) / raw_path


def _is_main_process() -> bool:
    try:
        import torch.distributed as dist
    except ImportError:
        return True
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _future_agents_payload(future_agents: FutureAgentTrajectory) -> dict[str, Any]:
    return {
        "boxes_xy_yaw_lw": np.asarray(future_agents.boxes_xy_yaw_lw, dtype=np.float32).copy(),
        "mask": np.asarray(future_agents.mask, dtype=np.bool_).copy(),
        "classes": tuple(future_agents.classes),
        "track_ids": tuple(future_agents.track_ids),
        "velocities_xy": np.asarray(future_agents.velocities_xy, dtype=np.float32).copy(),
        "frame": future_agents.frame,
        "dt_s": future_agents.dt_s,
    }


def _map_context_payload(window: CanonicalDrivingWindow) -> dict[str, Any]:
    if window.map_context is None:
        return {}
    payload: dict[str, Any] = {
        "route_polyline_xy": np.asarray(window.map_context.route_polyline_xy, dtype=np.float32).copy(),
        "lane_polylines_xy": tuple(
            np.asarray(polyline, dtype=np.float32).copy() for polyline in window.map_context.lane_polylines_xy
        ),
        "traffic_light_states": dict(window.map_context.traffic_light_states),
    }
    if window.map_context.speed_limit_mps is not None:
        payload["speed_limit_mps"] = float(window.map_context.speed_limit_mps)
    return payload


class DrivingManifestDataset:
    """Read `CanonicalDrivingWindow` records and emit StarVLA-compatible samples."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        window_root: str | Path | None = None,
        image_root: str | Path | None = None,
        camera_names: Sequence[str] | None = None,
        image_size: tuple[int, int] | int | None = None,
        include_state: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.window_root = Path(window_root) if window_root is not None else None
        self.image_root = Path(image_root) if image_root is not None else self.window_root
        self.camera_names = tuple(camera_names) if camera_names is not None else None
        self.image_size = _normalize_image_size(image_size)
        self.include_state = bool(include_state)
        self.records = read_manifest(self.manifest_path)
        if not self.records:
            raise DrivingSchemaError(f"manifest has no records: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def _read_window(self, record: ManifestRecord) -> CanonicalDrivingWindow:
        return read_window(_resolve_record_window_path(record, self.manifest_path, self.window_root))

    def _select_cameras(self, window: CanonicalDrivingWindow):
        if self.camera_names is None:
            return window.cameras
        cameras_by_name = {camera.name: camera for camera in window.cameras}
        missing = [name for name in self.camera_names if name not in cameras_by_name]
        if missing:
            raise DrivingSchemaError(f"window {window.sample_id} missing cameras: {missing}")
        return tuple(cameras_by_name[name] for name in self.camera_names)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        window = self._read_window(record)
        cameras = self._select_cameras(window)
        images = [
            resize_image(load_camera_image(camera, image_root=self.image_root), self.image_size)
            for camera in cameras
        ]
        trainability_scope = str(window.metadata.get("trainability_scope", "trajectory_action"))
        world_targets = dict(window.world_targets)

        sample: dict[str, Any] = {
            "image": images,
            "lang": window.navigation_text or str(window.metadata.get("command", "")),
            "action": np.asarray(window.target.values, dtype=np.float32).copy(),
            "action_mask": np.asarray(window.target.mask, dtype=np.bool_).copy(),
            "robot_tag": window.dataset,
            "dataset": window.dataset,
            "sample_id": window.sample_id,
            "scene_id": window.scene_id,
            "timestamp_ns": window.timestamp_ns,
            "camera_names": tuple(camera.name for camera in cameras),
            "world_targets": world_targets,
            "trainability_scope": trainability_scope,
            "pretraining_task": str(world_targets.get("pretraining_task", window.metadata.get("pretraining_task", ""))),
            "metadata": {
                "manifest": record.to_dict(),
                "window": dict(window.metadata),
            },
        }
        sample.update(_map_context_payload(window))
        if self.include_state:
            sample["state"] = pack_ego_state(window)
        if window.future_agents is not None:
            sample["future_agents"] = _future_agents_payload(window.future_agents)
        return sample

    def action_statistics(self) -> dict[str, object]:
        actions = [
            np.asarray(self._read_window(record).target.values, dtype=np.float32).copy()
            for record in self.records
        ]
        return compute_action_statistics(actions)

    def save_dataset_statistics(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        stats = self.action_statistics()
        payload = {
            "manifest_dataset": {
                "action": stats,
                "num_trajectories": len(self.records),
                "num_transitions": stats["num_transitions"],
            }
        }
        output_path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_driving_dataloader(cfg: Any):
    """Build a PyTorch dataloader from `cfg.datasets.vla_data`."""
    from torch.utils.data import DataLoader

    datasets_cfg = _cfg_get(cfg, "datasets")
    vla_cfg = _cfg_get(datasets_cfg, "vla_data")
    manifest_path = _cfg_get(vla_cfg, "manifest_path")
    if manifest_path is None:
        raise DrivingSchemaError("cfg.datasets.vla_data.manifest_path is required for driving manifests")

    dataset = DrivingManifestDataset(
        manifest_path,
        window_root=_cfg_get(vla_cfg, "window_root"),
        image_root=_cfg_get(vla_cfg, "image_root"),
        camera_names=_cfg_get(vla_cfg, "camera_names"),
        image_size=_cfg_get(vla_cfg, "image_size", _cfg_get(vla_cfg, "obs_image_size")),
        include_state=bool(_cfg_get(vla_cfg, "include_state", False)),
    )
    output_dir = _cfg_get(cfg, "output_dir")
    if output_dir is not None and _is_main_process():
        dataset.save_dataset_statistics(Path(output_dir) / "dataset_statistics.json")

    batch_size = int(_cfg_get(vla_cfg, "per_device_batch_size", 1))
    num_workers = int(_cfg_get(vla_cfg, "num_workers", 0))
    persistent_workers = bool(_cfg_get(vla_cfg, "persistent_workers", num_workers > 0))
    prefetch_factor = _cfg_get(vla_cfg, "prefetch_factor", None)
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "collate_fn": collate_driving_samples,
        "num_workers": num_workers,
        "pin_memory": bool(_cfg_get(vla_cfg, "pin_memory", False)),
        "persistent_workers": persistent_workers if num_workers > 0 else False,
        "shuffle": bool(_cfg_get(vla_cfg, "shuffle", False)),
    }
    if prefetch_factor is not None and num_workers > 0:
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(dataset, **loader_kwargs)
