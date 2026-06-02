"""Canonical driving records shared by adapters, dataloaders, and evaluators."""

from starVLA.canonical.manifest import (
    ManifestRecord,
    read_manifest,
    read_window,
    window_from_dict,
    window_to_dict,
    write_manifest,
    write_window,
)
from starVLA.canonical.schema import (
    AgentState,
    CameraFrame,
    CanonicalDrivingWindow,
    DrivingSchemaError,
    EgoState,
    FutureAgentTrajectory,
    MapContext,
    TrajectoryTarget,
)
from starVLA.canonical.validators import (
    ValidationIssue,
    assert_valid_manifest_record,
    assert_valid_window,
    validate_manifest_record,
    validate_window,
)

__all__ = [
    "AgentState",
    "CameraFrame",
    "CanonicalDrivingWindow",
    "DrivingSchemaError",
    "EgoState",
    "FutureAgentTrajectory",
    "ManifestRecord",
    "MapContext",
    "TrajectoryTarget",
    "ValidationIssue",
    "assert_valid_manifest_record",
    "assert_valid_window",
    "read_manifest",
    "read_window",
    "validate_manifest_record",
    "validate_window",
    "window_from_dict",
    "window_to_dict",
    "write_manifest",
    "write_window",
]
