"""Waymo E2E adapter helpers for canonical StarVLA manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from starVLA.adapters.record_adapter import RecordWindowConfig, build_window_from_record, write_manifest_from_records
from starVLA.canonical import CanonicalDrivingWindow


@dataclass(frozen=True)
class WaymoE2EAdapterConfig(RecordWindowConfig):
    dataset: str = "waymo_e2e"
    split: str = "mini_train"
    source_adapter: str = "waymo_e2e"


def build_window_from_waymo_e2e_record(
    record: Mapping[str, Any],
    config: WaymoE2EAdapterConfig | None = None,
) -> CanonicalDrivingWindow:
    return build_window_from_record(record, config or WaymoE2EAdapterConfig())


def write_manifest_from_waymo_e2e_records(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    config: WaymoE2EAdapterConfig | None = None,
    *,
    overwrite: bool = False,
) -> int:
    return write_manifest_from_records(records, output_dir, config or WaymoE2EAdapterConfig(), overwrite=overwrite)
