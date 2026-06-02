"""Basic trajectory metrics shared by driving evaluators."""

from __future__ import annotations

from typing import Any

import numpy as np

from starVLA.canonical.schema import DrivingSchemaError


def _validate_trajectory_pair(pred: Any, target: Any, mask: Any | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_array = np.asarray(pred, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    if pred_array.shape != target_array.shape:
        raise DrivingSchemaError(f"pred and target must share shape, got {pred_array.shape} and {target_array.shape}")
    if pred_array.ndim < 2 or pred_array.shape[-1] < 2:
        raise DrivingSchemaError(f"trajectories must have shape (..., T, D>=2), got {pred_array.shape}")
    if mask is None:
        mask_array = np.ones(pred_array.shape[-2], dtype=bool)
    else:
        mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != pred_array.shape[:-1]:
        if mask_array.shape == pred_array.shape[-2: -1]:
            mask_array = np.broadcast_to(mask_array, pred_array.shape[:-1])
        else:
            raise DrivingSchemaError(
                f"mask must match trajectory time shape {pred_array.shape[:-1]}, got {mask_array.shape}"
            )
    if not np.any(mask_array):
        raise DrivingSchemaError("mask must contain at least one valid step")
    return pred_array, target_array, mask_array


def trajectory_l2(pred: Any, target: Any, mask: Any | None = None, *, xy_dims: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Return per-step XY L2 distance for valid trajectory steps."""
    pred_array, target_array, mask_array = _validate_trajectory_pair(pred, target, mask)
    diff = pred_array[..., list(xy_dims)] - target_array[..., list(xy_dims)]
    distances = np.linalg.norm(diff, axis=-1)
    return distances[mask_array]


def trajectory_ade(pred: Any, target: Any, mask: Any | None = None, *, xy_dims: tuple[int, int] = (0, 1)) -> float:
    """Average displacement error over valid steps."""
    return float(np.mean(trajectory_l2(pred, target, mask, xy_dims=xy_dims)))


def trajectory_fde(pred: Any, target: Any, mask: Any | None = None, *, xy_dims: tuple[int, int] = (0, 1)) -> float:
    """Final displacement error at the last valid step."""
    pred_array, target_array, mask_array = _validate_trajectory_pair(pred, target, mask)
    valid_indices = np.flatnonzero(mask_array.reshape(-1))
    flat_pred = pred_array.reshape(-1, pred_array.shape[-1])
    flat_target = target_array.reshape(-1, target_array.shape[-1])
    last_index = int(valid_indices[-1])
    return float(np.linalg.norm(flat_pred[last_index, list(xy_dims)] - flat_target[last_index, list(xy_dims)]))
