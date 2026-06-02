"""Shared fixture-safe trajectory metrics for driving eval smokes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from starVLA.canonical import ManifestRecord, read_manifest, read_window
from starVLA.canonical.metrics import trajectory_ade, trajectory_fde


def resolve_window_path(record: ManifestRecord, manifest_path: str | Path) -> Path:
    if record.window_path is None:
        raise ValueError(f"manifest record {record.sample_id} is missing window_path")
    raw = Path(record.window_path)
    return raw if raw.is_absolute() else Path(manifest_path).parent / raw


def iter_targets(manifest_path: str | Path) -> Iterable[tuple[ManifestRecord, np.ndarray, np.ndarray]]:
    for record in read_manifest(manifest_path):
        window = read_window(resolve_window_path(record, manifest_path))
        yield record, np.asarray(window.target.values, dtype=np.float32), np.asarray(window.target.mask, dtype=np.bool_)


def open_loop_oracle_metrics(manifest_path: str | Path) -> dict[str, float | int]:
    """Return perfect-prediction ADE/FDE for fixture wiring checks."""
    ades: list[float] = []
    fdes: list[float] = []
    valid_steps = 0
    for _, target, mask in iter_targets(manifest_path):
        prediction_xy = target[:, :2]
        target_xy = target[:, :2]
        ades.append(trajectory_ade(prediction_xy, target_xy, mask))
        fdes.append(trajectory_fde(prediction_xy, target_xy, mask))
        valid_steps += int(mask.sum())
    return {
        "records": len(ades),
        "valid_target_steps": valid_steps,
        "ade": float(np.mean(ades)) if ades else 0.0,
        "fde": float(np.mean(fdes)) if fdes else 0.0,
    }
