"""Deterministic trajectory-to-control adapter.

This is a bounded placeholder for integration smoke tests. It is not a vehicle
controller and should be replaced by a calibrated controller in closed-loop
benchmarks or vehicle runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2

import numpy as np

from deployment.request import TrajectoryResponse


@dataclass(frozen=True)
class ControlCommand:
    steer: float
    throttle: float
    brake: float
    target_speed_mps: float
    limited: bool = True


def _clip(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def trajectory_to_control(
    response: TrajectoryResponse,
    *,
    current_speed_mps: float,
    max_steer_rad: float = 0.6,
    speed_gain: float = 0.4,
) -> ControlCommand:
    if current_speed_mps < 0:
        raise ValueError("current_speed_mps must be non-negative")
    valid_indices = np.flatnonzero(response.mask)
    if valid_indices.size == 0:
        raise ValueError("trajectory response has no valid steps")
    target = response.trajectory[int(valid_indices[0])]
    x, y = float(target[0]), float(target[1])
    heading_error = atan2(y, max(abs(x), 1e-3))
    steer = _clip(heading_error / max_steer_rad, -1.0, 1.0)
    if response.action_dim >= 4:
        target_speed = max(float(target[3]), 0.0)
    else:
        target_speed = float(np.linalg.norm(target[:2]) / response.dt_s)
    speed_error = target_speed - current_speed_mps
    throttle = _clip(speed_error * speed_gain, 0.0, 1.0)
    brake = _clip(-speed_error * speed_gain, 0.0, 1.0)
    return ControlCommand(
        steer=steer,
        throttle=throttle,
        brake=brake,
        target_speed_mps=target_speed,
        limited=True,
    )
