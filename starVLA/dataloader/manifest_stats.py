"""Dataset statistics for StarVLA-Drive action targets."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from starVLA.canonical import DrivingSchemaError


def _as_action_matrix(action: np.ndarray) -> np.ndarray:
    array = np.asarray(action, dtype=np.float32)
    if array.ndim != 2:
        raise DrivingSchemaError(f"action must have shape [T, D], got {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise DrivingSchemaError("action must contain at least one step and one dimension")
    return array


def compute_action_statistics(actions: Iterable[np.ndarray]) -> dict[str, object]:
    """Compute per-dimension statistics for action arrays."""
    matrices = [_as_action_matrix(action) for action in actions]
    if not matrices:
        raise DrivingSchemaError("actions must not be empty")

    action_dim = matrices[0].shape[1]
    for idx, matrix in enumerate(matrices):
        if matrix.shape[1] != action_dim:
            raise DrivingSchemaError(
                f"all actions must share action_dim={action_dim}; action[{idx}] has {matrix.shape[1]}"
            )

    stacked = np.concatenate(matrices, axis=0)
    finite = np.isfinite(stacked)
    if not finite.any():
        raise DrivingSchemaError("actions contain no finite values")

    return {
        "mean": np.nanmean(stacked, axis=0).astype(np.float32),
        "std": np.nanstd(stacked, axis=0).astype(np.float32),
        "min": np.nanmin(stacked, axis=0).astype(np.float32),
        "max": np.nanmax(stacked, axis=0).astype(np.float32),
        "q01": np.nanquantile(stacked, 0.01, axis=0).astype(np.float32),
        "q99": np.nanquantile(stacked, 0.99, axis=0).astype(np.float32),
        "valid_count": int(finite.sum()),
        "num_transitions": int(stacked.shape[0]),
        "action_dim": int(action_dim),
    }
