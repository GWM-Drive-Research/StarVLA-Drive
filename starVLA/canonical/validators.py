"""Validation helpers for canonical driving records."""

from __future__ import annotations

from dataclasses import dataclass

from starVLA.canonical.manifest import ManifestRecord
from starVLA.canonical.schema import CanonicalDrivingWindow, DrivingSchemaError


@dataclass(frozen=True)
class ValidationIssue:
    field: str
    message: str


def validate_window(window: CanonicalDrivingWindow) -> list[ValidationIssue]:
    """Return non-fatal validation issues for a canonical driving window."""
    issues: list[ValidationIssue] = []
    if window.target.frame != "ego":
        issues.append(
            ValidationIssue(
                field="target.frame",
                message="public driving action targets should be ego-frame by default",
            )
        )
    if "x" not in window.target.dimensions or "y" not in window.target.dimensions:
        issues.append(
            ValidationIssue(
                field="target.dimensions",
                message="trajectory target should include x and y dimensions",
            )
        )
    if not window.navigation_text and "command" not in window.metadata:
        issues.append(
            ValidationIssue(
                field="navigation_text",
                message="navigation text or metadata.command is recommended for VLA training",
            )
        )
    return issues


def assert_valid_window(window: CanonicalDrivingWindow) -> None:
    issues = validate_window(window)
    if issues:
        details = "; ".join(f"{issue.field}: {issue.message}" for issue in issues)
        raise DrivingSchemaError(details)


def validate_manifest_record(record: ManifestRecord) -> list[ValidationIssue]:
    """Return non-fatal validation issues for a manifest row."""
    issues: list[ValidationIssue] = []
    if record.window_path is None and not record.sensor_paths:
        issues.append(
            ValidationIssue(
                field="window_path",
                message="record should point to a canonical window or at least one sensor artifact",
            )
        )
    if record.action_horizon is None:
        issues.append(ValidationIssue(field="action_horizon", message="action horizon is recommended"))
    if record.action_dim is None:
        issues.append(ValidationIssue(field="action_dim", message="action dimension is recommended"))
    return issues


def assert_valid_manifest_record(record: ManifestRecord) -> None:
    issues = validate_manifest_record(record)
    if issues:
        details = "; ".join(f"{issue.field}: {issue.message}" for issue in issues)
        raise DrivingSchemaError(details)
