"""nuScenes adapter helpers for canonical StarVLA manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from starVLA.adapters.record_adapter import RecordWindowConfig, build_window_from_record, write_manifest_from_records
from starVLA.canonical import CanonicalDrivingWindow


@dataclass(frozen=True)
class NuScenesAdapterConfig(RecordWindowConfig):
    dataset: str = "nuscenes"
    split: str = "mini_train"
    source_adapter: str = "nuscenes"


def build_window_from_nuscenes_record(
    record: Mapping[str, Any],
    config: NuScenesAdapterConfig | None = None,
) -> CanonicalDrivingWindow:
    return build_window_from_record(record, config or NuScenesAdapterConfig())


def write_manifest_from_nuscenes_records(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    config: NuScenesAdapterConfig | None = None,
    *,
    overwrite: bool = False,
) -> int:
    return write_manifest_from_records(records, output_dir, config or NuScenesAdapterConfig(), overwrite=overwrite)
