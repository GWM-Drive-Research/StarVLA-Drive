"""Bench2Drive adapter helpers for canonical StarVLA manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from starVLA.adapters.record_adapter import RecordWindowConfig, build_window_from_record, write_manifest_from_records
from starVLA.canonical import CanonicalDrivingWindow


@dataclass(frozen=True)
class Bench2DriveAdapterConfig(RecordWindowConfig):
    dataset: str = "bench2drive"
    split: str = "mini_train"
    source_adapter: str = "bench2drive"


def build_window_from_bench2drive_record(
    record: Mapping[str, Any],
    config: Bench2DriveAdapterConfig | None = None,
) -> CanonicalDrivingWindow:
    return build_window_from_record(record, config or Bench2DriveAdapterConfig())


def write_manifest_from_bench2drive_records(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    config: Bench2DriveAdapterConfig | None = None,
    *,
    overwrite: bool = False,
) -> int:
    return write_manifest_from_records(records, output_dir, config or Bench2DriveAdapterConfig(), overwrite=overwrite)
