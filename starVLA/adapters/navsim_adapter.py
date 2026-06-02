"""NAVSIM/OpenScene adapter for canonical StarVLA manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from starVLA.adapters.record_adapter import RecordWindowConfig, build_window_from_record, write_manifest_from_records
from starVLA.canonical import CanonicalDrivingWindow


@dataclass(frozen=True)
class NavsimAdapterConfig(RecordWindowConfig):
    dataset: str = "navsim"
    split: str = "mini_train"
    source_adapter: str = "navsim"


def build_window_from_navsim_record(
    record: Mapping[str, Any],
    config: NavsimAdapterConfig | None = None,
) -> CanonicalDrivingWindow:
    return build_window_from_record(record, config or NavsimAdapterConfig())


def write_manifest_from_navsim_records(
    records: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    config: NavsimAdapterConfig | None = None,
    *,
    overwrite: bool = False,
) -> int:
    return write_manifest_from_records(records, output_dir, config or NavsimAdapterConfig(), overwrite=overwrite)
