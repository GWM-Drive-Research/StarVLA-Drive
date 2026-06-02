"""Build trainable canonical manifests from dataset-native JSONL records."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from starVLA.adapters import (
    Bench2DriveAdapterConfig,
    NavsimAdapterConfig,
    NuScenesAdapterConfig,
    WaymoE2EAdapterConfig,
    write_manifest_from_bench2drive_records,
    write_manifest_from_navsim_records,
    write_manifest_from_nuscenes_records,
    write_manifest_from_waymo_e2e_records,
)
from starVLA.adapters.record_adapter import RecordWindowConfig
from starVLA.adapters.record_adapter import write_manifest_from_records as write_manifest_from_generic_records
from starVLA.canonical import DrivingSchemaError

ConfigFactory = Callable[[str, int, int, float], RecordWindowConfig]
ManifestWriter = Callable[[Iterable[Mapping[str, Any]], str | Path, RecordWindowConfig, bool], int]


@dataclass(frozen=True)
class DatasetRecordSpec:
    canonical_name: str
    aliases: tuple[str, ...]
    config_factory: ConfigFactory
    writer: ManifestWriter


def _navsim_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> NavsimAdapterConfig:
    return NavsimAdapterConfig(
        split=split,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )


def _nuscenes_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> NuScenesAdapterConfig:
    return NuScenesAdapterConfig(
        split=split,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )


def _waymo_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> WaymoE2EAdapterConfig:
    return WaymoE2EAdapterConfig(
        split=split,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )


def _bench2drive_config(
    split: str,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
) -> Bench2DriveAdapterConfig:
    return Bench2DriveAdapterConfig(
        split=split,
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )


def _generic_py123d_config(
    dataset: str,
    split: str,
    action_horizon: int,
    action_dim: int,
    action_dt_s: float,
) -> RecordWindowConfig:
    return RecordWindowConfig(
        dataset=dataset,
        split=split,
        source_adapter="py123d",
        action_horizon=action_horizon,
        action_dim=action_dim,
        action_dt_s=action_dt_s,
    )


def _pandaset_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> RecordWindowConfig:
    return _generic_py123d_config("pandaset", split, action_horizon, action_dim, action_dt_s)


def _argoverse2_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> RecordWindowConfig:
    return _generic_py123d_config("argoverse2", split, action_horizon, action_dim, action_dt_s)


def _nuplan_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> RecordWindowConfig:
    return _generic_py123d_config("nuplan", split, action_horizon, action_dim, action_dt_s)


def _kitti360_config(split: str, action_horizon: int, action_dim: int, action_dt_s: float) -> RecordWindowConfig:
    return _generic_py123d_config("kitti360", split, action_horizon, action_dim, action_dt_s)


def _writer_with_overwrite(
    writer: Callable[..., int],
) -> ManifestWriter:
    def wrapped(
        records: Iterable[Mapping[str, Any]],
        output_dir: str | Path,
        config: RecordWindowConfig,
        overwrite: bool,
    ) -> int:
        return writer(records, output_dir, config, overwrite=overwrite)

    return wrapped


DATASET_RECORD_SPECS: tuple[DatasetRecordSpec, ...] = (
    DatasetRecordSpec(
        canonical_name="navsim",
        aliases=("navsim", "openscene"),
        config_factory=_navsim_config,
        writer=_writer_with_overwrite(write_manifest_from_navsim_records),
    ),
    DatasetRecordSpec(
        canonical_name="nuscenes",
        aliases=("nuscenes", "nuScenes"),
        config_factory=_nuscenes_config,
        writer=_writer_with_overwrite(write_manifest_from_nuscenes_records),
    ),
    DatasetRecordSpec(
        canonical_name="waymo_e2e",
        aliases=("waymo_e2e", "waymo-e2e", "wod_e2e", "wod-e2e", "waymo"),
        config_factory=_waymo_config,
        writer=_writer_with_overwrite(write_manifest_from_waymo_e2e_records),
    ),
    DatasetRecordSpec(
        canonical_name="bench2drive",
        aliases=("bench2drive", "bench-2-drive", "b2d"),
        config_factory=_bench2drive_config,
        writer=_writer_with_overwrite(write_manifest_from_bench2drive_records),
    ),
    DatasetRecordSpec(
        canonical_name="pandaset",
        aliases=("pandaset", "panda-set", "panda_set"),
        config_factory=_pandaset_config,
        writer=_writer_with_overwrite(write_manifest_from_generic_records),
    ),
    DatasetRecordSpec(
        canonical_name="argoverse2",
        aliases=("argoverse2", "argoverse-2", "av2"),
        config_factory=_argoverse2_config,
        writer=_writer_with_overwrite(write_manifest_from_generic_records),
    ),
    DatasetRecordSpec(
        canonical_name="nuplan",
        aliases=("nuplan", "nu-plan"),
        config_factory=_nuplan_config,
        writer=_writer_with_overwrite(write_manifest_from_generic_records),
    ),
    DatasetRecordSpec(
        canonical_name="kitti360",
        aliases=("kitti360", "kitti-360", "kitti_360"),
        config_factory=_kitti360_config,
        writer=_writer_with_overwrite(write_manifest_from_generic_records),
    ),
)

DATASET_RECORD_SPECS_BY_NAME = {
    alias.lower().replace("-", "_"): spec
    for spec in DATASET_RECORD_SPECS
    for alias in (spec.canonical_name, *spec.aliases)
}


def read_record_jsonl(input_jsonl: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Read mapping records from JSONL, preserving source order."""
    if limit is not None and limit < 0:
        raise DrivingSchemaError("limit must be non-negative")

    rows: list[dict[str, Any]] = []
    path = Path(input_jsonl)
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if limit is not None and len(rows) >= limit:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DrivingSchemaError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise DrivingSchemaError(f"Expected object record in {path}:{line_no}")
            rows.append(row)
    return rows


def resolve_dataset_spec(dataset: str) -> DatasetRecordSpec:
    key = dataset.lower().replace("-", "_")
    if key not in DATASET_RECORD_SPECS_BY_NAME:
        choices = ", ".join(sorted({spec.canonical_name for spec in DATASET_RECORD_SPECS}))
        raise DrivingSchemaError(f"Unsupported records dataset '{dataset}'. Expected one of: {choices}")
    return DATASET_RECORD_SPECS_BY_NAME[key]


def _canonicalize_records(
    rows: Iterable[Mapping[str, Any]],
    config: RecordWindowConfig,
) -> list[dict[str, Any]]:
    return [{**dict(row), "dataset": config.dataset, "split": config.split} for row in rows]


def build_manifest_from_records(
    input_jsonl: str | Path,
    output_dir: str | Path,
    dataset: str,
    *,
    split: str = "mini_train",
    action_horizon: int = 16,
    action_dim: int = 6,
    action_dt_s: float = 0.5,
    limit: int | None = None,
    overwrite: bool = False,
) -> int:
    """Convert StarVLA record JSONL into trainable windows plus `manifest.jsonl`."""
    if action_horizon <= 0:
        raise DrivingSchemaError("action_horizon must be positive")
    if action_dim <= 0:
        raise DrivingSchemaError("action_dim must be positive")
    if action_dt_s <= 0:
        raise DrivingSchemaError("action_dt_s must be positive")

    output_path = Path(output_dir)
    manifest_path = output_path / "manifest.jsonl"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {manifest_path}")

    spec = resolve_dataset_spec(dataset)
    config = spec.config_factory(split, action_horizon, action_dim, action_dt_s)
    rows = read_record_jsonl(input_jsonl, limit=limit)
    records = _canonicalize_records(rows, config)
    return spec.writer(records, output_path, config, overwrite)


def dataset_choices() -> tuple[str, ...]:
    return tuple(sorted({spec.canonical_name for spec in DATASET_RECORD_SPECS}))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a trainable StarVLA canonical manifest from dataset-native JSONL records."
    )
    parser.add_argument("--dataset", required=True, help=f"Dataset adapter. Choices: {', '.join(dataset_choices())}")
    parser.add_argument("--input-jsonl", required=True, help="Input JSONL records path.")
    parser.add_argument("--output-dir", required=True, help="Output directory for windows and manifest.jsonl.")
    parser.add_argument("--split", default="mini_train", help="Canonical split written into manifest records.")
    parser.add_argument("--action-horizon", type=int, default=16, help="Trajectory target horizon.")
    parser.add_argument("--action-dim", type=int, default=6, help="Trajectory target dimension.")
    parser.add_argument("--action-dt-s", type=float, default=0.5, help="Trajectory target timestep in seconds.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum records to convert.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing windows and manifest.")
    args = parser.parse_args(argv)

    count = build_manifest_from_records(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        dataset=args.dataset,
        split=args.split,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        action_dt_s=args.action_dt_s,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(f"Wrote {count} records to {Path(args.output_dir) / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
