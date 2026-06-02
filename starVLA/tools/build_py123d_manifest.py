"""Build canonical manifests from py123d-supported raw datasets.

This CLI intentionally imports py123d only inside dataset-specific builders so
the StarVLA training stack remains independent from py123d at runtime.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from starVLA.adapters import Py123DWindowConfig, iter_py123d_frame_sequence_scenes, write_manifest_from_py123d_scenes
from starVLA.canonical import DrivingSchemaError


def build_py123d_manifest(
    *,
    dataset: str,
    data_root: str | Path,
    output_dir: str | Path,
    split: str,
    log_name: str | None = None,
    limit: int = 2,
    stride: int = 1,
    action_horizon: int = 16,
    action_dim: int = 6,
    camera_scale: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert a tiny py123d-backed raw dataset slice into a StarVLA manifest."""

    if limit <= 0:
        raise DrivingSchemaError("limit must be positive")
    dataset_key = dataset.lower().replace("-", "_")
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"py123d data root does not exist: {root}")

    log_parser = _build_log_parser(dataset_key, root, split=split, log_name=log_name)
    scenes = iter_py123d_frame_sequence_scenes(
        log_parser,
        data_root=root,
        action_horizon=action_horizon,
        limit=limit,
        stride=stride,
    )
    count = write_manifest_from_py123d_scenes(
        scenes,
        output_dir,
        Py123DWindowConfig(
            action_horizon=action_horizon,
            action_dim=action_dim,
            camera_scale=camera_scale,
        ),
        overwrite=overwrite,
    )
    return {
        "format": "starvla_py123d_manifest_build_v1",
        "dataset": dataset_key,
        "split": split,
        "data_root": str(root),
        "output_dir": str(output_dir),
        "manifest_path": str(Path(output_dir) / "manifest.jsonl"),
        "log_name": log_name or _log_name_from_parser(log_parser),
        "records": count,
    }


def _build_log_parser(dataset: str, root: Path, *, split: str, log_name: str | None) -> Any:
    if dataset in {"pandaset", "panda_set"}:
        return _build_pandaset_log_parser(root, split=split, log_name=log_name)
    if dataset in {"argoverse2", "av2"}:
        return _build_av2_log_parser(root, split=split, log_name=log_name)
    raise DrivingSchemaError(f"Unsupported py123d manifest dataset: {dataset}. Supported: pandaset, argoverse2")


def _build_pandaset_log_parser(root: Path, *, split: str, log_name: str | None) -> Any:
    from py123d.parser.pandaset.pandaset_parser import PandasetParser

    py123d_split = split if split.startswith("pandaset_") else "pandaset_train"
    selected_log = log_name or _first_child_dir(root)
    if selected_log is None:
        raise DrivingSchemaError(f"No PandaSet log directories found under {root}")
    parser = PandasetParser(
        splits=[py123d_split],
        pandaset_data_root=root,
        train_log_names=[selected_log] if py123d_split == "pandaset_train" else None,
        val_log_names=[selected_log] if py123d_split == "pandaset_val" else None,
        test_log_names=[selected_log] if py123d_split == "pandaset_test" else None,
    )
    return _single_log_parser(parser.get_log_parsers(), dataset="pandaset", log_name=selected_log)


def _build_av2_log_parser(root: Path, *, split: str, log_name: str | None) -> Any:
    from py123d.parser.av2.av2_sensor_parser import Av2SensorParser

    sensor_root = root / "sensor" if (root / "sensor").exists() else root
    py123d_split = split if split.startswith("av2-sensor_") else "av2-sensor_train"
    parser = Av2SensorParser(splits=[py123d_split], av2_sensor_root=sensor_root)
    log_parsers = parser.get_log_parsers()
    if log_name is not None:
        log_parsers = [
            parser
            for parser in log_parsers
            if str(getattr(parser.get_log_metadata(), "log_name", "")) == log_name
        ]
    return _single_log_parser(log_parsers, dataset="argoverse2", log_name=log_name)


def _single_log_parser(log_parsers: Iterable[Any], *, dataset: str, log_name: str | None) -> Any:
    parsers = list(log_parsers)
    if not parsers:
        suffix = f" for log {log_name}" if log_name else ""
        raise DrivingSchemaError(f"No {dataset} py123d log parsers found{suffix}")
    return parsers[0]


def _first_child_dir(root: Path) -> str | None:
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        if child.is_dir():
            return child.name
    return None


def _log_name_from_parser(log_parser: Any) -> str:
    try:
        return str(getattr(log_parser.get_log_metadata(), "log_name", ""))
    except Exception:
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from a py123d raw dataset slice.")
    parser.add_argument("--dataset", required=True, choices=("pandaset", "argoverse2", "av2"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--log-name")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--camera-scale", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-json")
    args = parser.parse_args(argv)

    summary = build_py123d_manifest(
        dataset=args.dataset,
        data_root=args.data_root,
        output_dir=args.output_dir,
        split=args.split,
        log_name=args.log_name,
        limit=args.limit,
        stride=args.stride,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        camera_scale=args.camera_scale,
        overwrite=args.overwrite,
    )
    if args.summary_json:
        path = Path(args.summary_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
