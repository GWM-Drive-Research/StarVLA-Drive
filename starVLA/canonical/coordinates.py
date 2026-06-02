"""Coordinate transforms for canonical driving records."""

from __future__ import annotations

from typing import Any

import numpy as np

from starVLA.canonical.schema import DrivingSchemaError


def normalize_angle(angle: Any) -> np.ndarray:
    """Normalize radians to the [-pi, pi) interval."""
    values = np.asarray(angle, dtype=np.float64)
    return (values + np.pi) % (2.0 * np.pi) - np.pi


def _pose_xy_yaw_array(name: str, pose_xy_yaw: Any) -> np.ndarray:
    pose = np.asarray(pose_xy_yaw, dtype=np.float64)
    if pose.shape != (3,):
        raise DrivingSchemaError(f"{name} must have shape (3,), got {pose.shape}")
    return pose


def _points_xy_array(name: str, points_xy: Any) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 2:
        raise DrivingSchemaError(f"{name} must have trailing shape (..., 2), got {points.shape}")
    return points


def _poses_xy_yaw_array(name: str, poses_xy_yaw: Any) -> np.ndarray:
    poses = np.asarray(poses_xy_yaw, dtype=np.float64)
    if poses.ndim < 1 or poses.shape[-1] != 3:
        raise DrivingSchemaError(f"{name} must have trailing shape (..., 3), got {poses.shape}")
    return poses


def rotation_matrix_2d(yaw: float) -> np.ndarray:
    """Return a 2D body-to-world rotation matrix."""
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    return np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=np.float64)


def world_to_ego_points(points_xy: Any, ego_pose_xy_yaw: Any) -> np.ndarray:
    """Transform world-frame XY points into ego frame.

    Ego frame follows the autonomous-driving convention used by the canonical
    contract: x points forward and y points left.
    """
    points = _points_xy_array("points_xy", points_xy)
    ego_pose = _pose_xy_yaw_array("ego_pose_xy_yaw", ego_pose_xy_yaw)
    rotation = rotation_matrix_2d(float(ego_pose[2]))
    return (points - ego_pose[:2]) @ rotation


def ego_to_world_points(points_xy: Any, ego_pose_xy_yaw: Any) -> np.ndarray:
    """Transform ego-frame XY points into world frame."""
    points = _points_xy_array("points_xy", points_xy)
    ego_pose = _pose_xy_yaw_array("ego_pose_xy_yaw", ego_pose_xy_yaw)
    rotation = rotation_matrix_2d(float(ego_pose[2]))
    return points @ rotation.T + ego_pose[:2]


def world_to_ego_poses(poses_xy_yaw: Any, ego_pose_xy_yaw: Any) -> np.ndarray:
    """Transform world-frame SE2 poses into ego-frame SE2 poses."""
    poses = _poses_xy_yaw_array("poses_xy_yaw", poses_xy_yaw)
    ego_pose = _pose_xy_yaw_array("ego_pose_xy_yaw", ego_pose_xy_yaw)
    result = np.empty_like(poses, dtype=np.float64)
    result[..., :2] = world_to_ego_points(poses[..., :2], ego_pose)
    result[..., 2] = normalize_angle(poses[..., 2] - ego_pose[2])
    return result


def ego_to_world_poses(poses_xy_yaw: Any, ego_pose_xy_yaw: Any) -> np.ndarray:
    """Transform ego-frame SE2 poses into world-frame SE2 poses."""
    poses = _poses_xy_yaw_array("poses_xy_yaw", poses_xy_yaw)
    ego_pose = _pose_xy_yaw_array("ego_pose_xy_yaw", ego_pose_xy_yaw)
    result = np.empty_like(poses, dtype=np.float64)
    result[..., :2] = ego_to_world_points(poses[..., :2], ego_pose)
    result[..., 2] = normalize_angle(poses[..., 2] + ego_pose[2])
    return result
