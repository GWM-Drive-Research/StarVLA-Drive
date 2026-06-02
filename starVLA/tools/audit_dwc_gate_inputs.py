"""Audit private DWC inputs before claiming real dataset trainability.

The checks in this module are intentionally shallow. They verify fixed files,
directory layout, and optional parser dependencies without walking large shared
mounts or opening multi-gigabyte archives.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

P2_PY123D_DATASETS = {
    "argoverse2": "DWC_AV2_ROOT",
    "nuplan": "DWC_NUPLAN_ROOT",
    "kitti360": "DWC_KITTI360_ROOT",
    "pandaset": "DWC_PANDASET_ROOT",
}
AV2_ROOT_NAME_HINTS = ("av2", "argoverse")
KITTI360_ROOT_NAME_HINTS = ("kitti360", "kitti-360", "kitti_360")
KITTI360_REQUIRED_DIRS = ("data_2d_raw", "data_3d_raw", "data_poses", "calibration")
DATASET_CONTAINER_NAME_HINTS = ("auto", "dataset", "datasets", "public")


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _module_installed(name: str, installed_modules: set[str] | None) -> bool:
    if installed_modules is not None:
        return name in installed_modules
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _has_files(path: Path, pattern: str) -> bool:
    return path.exists() and any(path.glob(pattern))


def _tfrecord_counts(root: Path) -> dict[str, int]:
    counts = {"train": 0, "val": 0, "test": 0, "other": 0}
    if not root.exists():
        return counts
    paths = list(root.glob("*.tfrecord-*")) + list(root.glob("*/*.tfrecord-*"))
    for path in paths:
        name = path.name.lower()
        if name.startswith("train"):
            counts["train"] += 1
        elif name.startswith("val") or name.startswith("validation"):
            counts["val"] += 1
        elif name.startswith("test"):
            counts["test"] += 1
        else:
            counts["other"] += 1
    return counts


def audit_waymo_e2e_inputs(
    root: str | Path | None,
    *,
    installed_modules: set[str] | None = None,
) -> dict[str, object]:
    """Return a shallow readiness report for a Waymo E2E mounted root."""
    if root is None:
        return {
            "exists": False,
            "path": None,
            "tfrecord_counts": {"train": 0, "val": 0, "test": 0, "other": 0},
            "cluster_metadata_exists": False,
            "parser_dependencies": {
                "tensorflow": _module_installed("tensorflow", installed_modules),
                "waymo_open_dataset": _module_installed("waymo_open_dataset", installed_modules),
                "waymo_e2e_proto": _module_installed(
                    "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
                    installed_modules,
                ),
                "google.protobuf": _module_installed("google.protobuf", installed_modules),
            },
            "framing_probe_ready": False,
            "trainability_ready": False,
            "official_sdk_ready": False,
            "issues": ["missing_waymo_root"],
            "official_sdk_issues": ["missing_waymo_root"],
        }

    root_path = Path(root)
    counts = _tfrecord_counts(root_path)
    deps = {
        "tensorflow": _module_installed("tensorflow", installed_modules),
        "waymo_open_dataset": _module_installed("waymo_open_dataset", installed_modules),
        "waymo_e2e_proto": _module_installed(
            "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
            installed_modules,
        ),
        "google.protobuf": _module_installed("google.protobuf", installed_modules),
    }
    cluster_metadata_exists = (root_path / "val_sequence_name_to_scenario_cluster.json").exists()
    issues: list[str] = []
    official_sdk_issues: list[str] = []
    if not root_path.exists():
        issues.append("missing_waymo_root")
        official_sdk_issues.append("missing_waymo_root")
    if counts["train"] + counts["val"] == 0:
        issues.append("missing_train_or_val_tfrecords")
        official_sdk_issues.append("missing_train_or_val_tfrecords")
    if not deps["tensorflow"]:
        official_sdk_issues.append("missing_tensorflow")
    if not deps["waymo_open_dataset"]:
        issues.append("missing_waymo_open_dataset")
        official_sdk_issues.append("missing_waymo_open_dataset")
    if not deps["waymo_e2e_proto"]:
        issues.append("missing_waymo_e2e_proto")

    return {
        "exists": root_path.exists(),
        "path": str(root_path),
        "tfrecord_counts": counts,
        "cluster_metadata_exists": cluster_metadata_exists,
        "parser_dependencies": deps,
        "framing_probe_ready": root_path.exists() and sum(counts.values()) > 0,
        "trainability_ready": (
            root_path.exists()
            and counts["train"] + counts["val"] > 0
            and deps["waymo_e2e_proto"]
        ),
        "official_sdk_ready": (
            root_path.exists()
            and counts["train"] + counts["val"] > 0
            and deps["tensorflow"]
            and deps["waymo_open_dataset"]
        ),
        "issues": issues,
        "official_sdk_issues": official_sdk_issues,
    }


def _navsim_extracted_layout(dataset_root: Path) -> dict[str, bool]:
    return {
        "navsim_logs": (dataset_root / "navsim_logs").exists(),
        "navsim_logs_test": (dataset_root / "navsim_logs" / "test").exists(),
        "test_navsim_logs": (dataset_root / "test_navsim_logs").exists(),
        "trainval_navsim_logs": (dataset_root / "trainval_navsim_logs").exists(),
        "private_test_hard_navsim_log": (dataset_root / "private_test_hard_navsim_log").exists(),
        "sensor_blobs": (dataset_root / "sensor_blobs").exists(),
        "sensor_blobs_test": (dataset_root / "sensor_blobs" / "test").exists(),
        "test_sensor_blobs": (dataset_root / "test_sensor_blobs").exists(),
        "trainval_sensor_blobs": (dataset_root / "trainval_sensor_blobs").exists(),
        "private_test_hard_navsim_sensor": (dataset_root / "private_test_hard_navsim_sensor").exists(),
        "navhard_sensor_blobs": (dataset_root / "navhard_two_stage" / "sensor_blobs").exists(),
        "navhard_synthetic_scene_pickles": (
            dataset_root / "navhard_two_stage" / "synthetic_scene_pickles"
        ).exists(),
    }


def _navsim_package_summary(package_root: Path | None) -> dict[str, object]:
    if package_root is None:
        return {"exists": False, "has_archives": False, "archives": []}
    archives = []
    if package_root.exists():
        for child in package_root.glob("**/*"):
            if child.is_file() and child.suffix in {".gz", ".tgz", ".tar"}:
                archives.append(child.name)
                if len(archives) >= 8:
                    break
    return {
        "exists": package_root.exists(),
        "has_archives": bool(archives),
        "archives": archives,
    }


def audit_navsim_inputs(
    *,
    dataset_root: str | Path | None,
    package_root: str | Path | None,
    devkit_root: str | Path | None,
    metric_cache: str | Path | None,
) -> dict[str, object]:
    """Return a shallow readiness report for NAVSIM official evaluation."""
    dataset_path = Path(dataset_root) if dataset_root is not None else None
    package_path = Path(package_root) if package_root is not None else None
    devkit_path = Path(devkit_root) if devkit_root is not None else None
    metric_cache_path = Path(metric_cache) if metric_cache is not None else None

    layout = _navsim_extracted_layout(dataset_path) if dataset_path is not None else {}
    devkit_entrypoint = (
        devkit_path / "navsim" / "planning" / "script" / "run_pdm_score.py"
        if devkit_path is not None
        else None
    )
    metric_cache_metadata = (
        metric_cache_path is not None
        and metric_cache_path.exists()
        and (metric_cache_path / "metadata").exists()
        and any((metric_cache_path / "metadata").glob("*.csv"))
    )
    issues: list[str] = []
    if dataset_path is None or not dataset_path.exists():
        issues.append("missing_openscene_dataset_root")
    else:
        has_logs = any(
            layout.get(key)
            for key in (
                "navsim_logs",
                "test_navsim_logs",
                "trainval_navsim_logs",
                "private_test_hard_navsim_log",
            )
        )
        has_sensors = any(
            layout.get(key)
            for key in (
                "sensor_blobs",
                "test_sensor_blobs",
                "trainval_sensor_blobs",
                "private_test_hard_navsim_sensor",
            )
        )
        if not has_logs:
            issues.append("missing_extracted_navsim_logs")
        if not has_sensors:
            issues.append("missing_extracted_sensor_blobs")
        if not layout.get("navhard_sensor_blobs"):
            issues.append("missing_navhard_sensor_blobs")
        if not layout.get("navhard_synthetic_scene_pickles"):
            issues.append("missing_navhard_synthetic_scene_pickles")
    if devkit_entrypoint is None or not devkit_entrypoint.exists():
        issues.append("missing_navsim_run_pdm_score")
    if not metric_cache_metadata:
        issues.append("missing_metric_cache_metadata")

    return {
        "dataset_root": str(dataset_path) if dataset_path is not None else None,
        "dataset_root_exists": bool(dataset_path is not None and dataset_path.exists()),
        "package_root": _navsim_package_summary(package_path),
        "extracted_layout": layout,
        "devkit_root": str(devkit_path) if devkit_path is not None else None,
        "devkit_entrypoint_exists": bool(devkit_entrypoint is not None and devkit_entrypoint.exists()),
        "metric_cache": str(metric_cache_path) if metric_cache_path is not None else None,
        "metric_cache_metadata_exists": metric_cache_metadata,
        "official_eval_ready": not issues,
        "issues": issues,
    }


def _root_summary(path: str | Path | None) -> dict[str, object]:
    if path is None:
        return {"path": None, "exists": False, "sample_entries": []}
    root = Path(path)
    entries: list[str] = []
    if root.exists():
        for child in sorted(root.iterdir(), key=lambda item: item.name):
            entries.append(child.name)
            if len(entries) >= 8:
                break
    return {
        "path": str(root),
        "exists": root.exists(),
        "sample_entries": entries,
    }


def _sample_entries(summary: Mapping[str, object]) -> list[str]:
    entries = summary.get("sample_entries", ())
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        return []
    return [str(entry) for entry in entries]


def _has_named_entry(entries: Sequence[str], *needles: str) -> bool:
    lowered = [entry.lower() for entry in entries]
    return any(any(needle in entry for needle in needles) for entry in lowered)


def _has_entry_suffix(entries: Sequence[str], *suffixes: str) -> bool:
    return any(entry.lower().endswith(suffixes) for entry in entries)


def _has_shallow_file(root: Path, patterns: Sequence[str]) -> bool:
    if not root.exists():
        return False
    return any(any(root.glob(pattern)) for pattern in patterns)


def locate_p2_candidate_roots(
    search_roots: Sequence[str | Path],
    *,
    max_depth: int = 5,
    max_candidates_per_dataset: int = 24,
) -> dict[str, list[dict[str, object]]]:
    """Return bounded AV2/KITTI-360 candidate root classifications.

    The locator is intentionally shallow and path-agnostic. It helps DWC runs
    distinguish "dataset not mounted" from "candidate exists but is not the
    standard py123d/raw layout" without baking private paths into the repo.
    """

    av2_candidates = _find_named_candidate_dirs(
        search_roots,
        name_hints=AV2_ROOT_NAME_HINTS,
        max_depth=max_depth,
        max_candidates=max_candidates_per_dataset,
    )
    kitti360_candidates = _find_named_candidate_dirs(
        search_roots,
        name_hints=KITTI360_ROOT_NAME_HINTS,
        max_depth=max_depth,
        max_candidates=max_candidates_per_dataset,
    )
    return {
        "argoverse2": [_classify_av2_candidate(path) for path in av2_candidates],
        "kitti360": [_classify_kitti360_candidate(path) for path in kitti360_candidates],
    }


def _find_named_candidate_dirs(
    search_roots: Sequence[str | Path],
    *,
    name_hints: Sequence[str],
    max_depth: int,
    max_candidates: int,
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()
    queue: list[tuple[Path, int]] = [(Path(root), 0) for root in search_roots]
    while queue and len(candidates) < max_candidates:
        path, depth = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        if not path.exists() or not path.is_dir():
            continue
        lowered = path.name.lower()
        if any(hint in lowered for hint in name_hints):
            candidates.append(path)
            if len(candidates) >= max_candidates:
                break
        if depth >= max_depth:
            continue
        try:
            children = sorted(
                (child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")),
                key=lambda child: child.name,
            )
        except OSError:
            continue
        queue.extend(
            (child, depth + 1)
            for child in children
            if _should_descend_for_candidate_search(child, depth=depth, name_hints=name_hints)
        )
    return candidates


def _should_descend_for_candidate_search(path: Path, *, depth: int, name_hints: Sequence[str]) -> bool:
    name = path.name.lower()
    if depth == 0:
        return True
    return any(hint in name for hint in (*name_hints, *DATASET_CONTAINER_NAME_HINTS))


def _av2_split_dirs(root: Path) -> list[str]:
    sensor_root = root / "sensor" if (root / "sensor").exists() else root
    return [split for split in ("train", "val", "test") if (sensor_root / split).exists()]


def _classify_av2_candidate(root: Path) -> dict[str, object]:
    summary = _root_summary(root)
    entries = _sample_entries(summary)
    split_dirs = _av2_split_dirs(root)
    issues: list[str] = []
    if not summary["sample_entries"]:
        issues.append("empty_candidate_root")
    if not split_dirs:
        issues.append("missing_av2_standard_sensor_split")
    candidate_kind = _av2_candidate_kind(root, entries=entries, split_dirs=split_dirs)
    issues.extend(_av2_candidate_kind_issues(candidate_kind))
    trajectory_action_ready = candidate_kind == "standard_trajectory_action_root"
    return {
        **summary,
        "status": "standard_root" if trajectory_action_ready else "candidate_non_standard",
        "candidate_kind": candidate_kind,
        "trainability_scope": _candidate_trainability_scope(candidate_kind),
        "trajectory_action_ready": trajectory_action_ready,
        "pretraining_only": _candidate_trainability_scope(candidate_kind) == "pretraining_only",
        "standard_sensor_splits": split_dirs,
        "missing_standard_sensor_split": not bool(split_dirs),
        "issues": _dedupe(issues),
    }


def _classify_kitti360_candidate(root: Path) -> dict[str, object]:
    summary = _root_summary(root)
    entries = _sample_entries(summary)
    missing_dirs = [name for name in KITTI360_REQUIRED_DIRS if not (root / name).exists()]
    issues = [f"missing_kitti360_standard_dir:{name}" for name in missing_dirs]
    if not summary["sample_entries"]:
        issues.append("empty_candidate_root")
    if (root / "data").exists() and missing_dirs:
        issues.append("non_standard_kitti360_fallback_data_dir")
    candidate_kind = _kitti360_candidate_kind(root, entries=entries, missing_dirs=missing_dirs)
    issues.extend(_kitti360_candidate_kind_issues(candidate_kind))
    trajectory_action_ready = candidate_kind == "standard_trajectory_action_root"
    return {
        **summary,
        "status": "standard_root" if trajectory_action_ready else "candidate_non_standard",
        "candidate_kind": candidate_kind,
        "trainability_scope": _candidate_trainability_scope(candidate_kind),
        "trajectory_action_ready": trajectory_action_ready,
        "pretraining_only": _candidate_trainability_scope(candidate_kind) == "pretraining_only",
        "required_dirs": list(KITTI360_REQUIRED_DIRS),
        "missing_required_dirs": missing_dirs,
        "issues": _dedupe(issues),
    }


def _av2_candidate_kind(root: Path, *, entries: Sequence[str], split_dirs: Sequence[str]) -> str:
    if split_dirs:
        return "standard_trajectory_action_root"
    if not entries:
        return "empty_root"
    if _has_entry_suffix(entries, ".tar", ".tar.gz", ".tgz") and _has_named_entry(entries, "argoverse"):
        return "vqa_image_archive"
    if _has_named_entry(entries, "argoverse") or "hf_unstructed" in root.name.lower():
        return "dataset_container"
    return "unknown_non_standard"


def _kitti360_candidate_kind(root: Path, *, entries: Sequence[str], missing_dirs: Sequence[str]) -> str:
    lowered_name = root.name.lower()
    if not missing_dirs and entries:
        return "standard_trajectory_action_root"
    if not entries:
        return "empty_root"
    if _has_shallow_file(root, ("data/*.parquet", "*.parquet")):
        return "pointcloud_segmentation_pretraining"
    if (
        "gs_preprocessed" in lowered_name
        or _has_named_entry(entries, "gs_preprocessed", "kitti_360_subset_chunk_gs_preprocessed")
        or _has_shallow_file(root, ("test/*.npy", "test/*/*.npy", "*/*.npy"))
    ):
        return "preprocessed_world_model_features"
    if "sscbench" in lowered_name or _has_named_entry(entries, "sscbench"):
        return "semantic_scene_completion_pretraining"
    if _has_named_entry(entries, "chunk_mini_val_set_suite") or "chunk_mini_val_set_suite" in lowered_name:
        return "preprocessed_world_model_features"
    if (root / "data").exists():
        return "pointcloud_segmentation_pretraining"
    if _has_named_entry(entries, ".cache") or "hf" in lowered_name:
        return "dataset_container"
    return "unknown_non_standard"


def _av2_candidate_kind_issues(candidate_kind: str) -> list[str]:
    if candidate_kind == "vqa_image_archive":
        return ["non_standard_av2_vqa_image_archive", "trajectory_action_labels_missing"]
    if candidate_kind == "dataset_container":
        return ["non_standard_dataset_container", "trajectory_action_labels_missing"]
    if candidate_kind == "unknown_non_standard":
        return ["trajectory_action_labels_missing"]
    return []


def _kitti360_candidate_kind_issues(candidate_kind: str) -> list[str]:
    if candidate_kind == "pointcloud_segmentation_pretraining":
        return [
            "non_standard_kitti360_pointcloud_segmentation_pretraining",
            "trajectory_action_labels_missing",
        ]
    if candidate_kind == "preprocessed_world_model_features":
        return [
            "non_standard_kitti360_preprocessed_world_model_features",
            "trajectory_action_labels_missing",
        ]
    if candidate_kind == "semantic_scene_completion_pretraining":
        return [
            "non_standard_kitti360_semantic_scene_completion_pretraining",
            "trajectory_action_labels_missing",
        ]
    if candidate_kind == "dataset_container":
        return ["non_standard_dataset_container", "trajectory_action_labels_missing"]
    if candidate_kind == "unknown_non_standard":
        return ["trajectory_action_labels_missing"]
    return []


def _candidate_trainability_scope(candidate_kind: str) -> str:
    if candidate_kind == "standard_trajectory_action_root":
        return "trajectory_action"
    if candidate_kind in {
        "vqa_image_archive",
        "pointcloud_segmentation_pretraining",
        "preprocessed_world_model_features",
        "semantic_scene_completion_pretraining",
    }:
        return "pretraining_only"
    return "none"


def _candidate_root_summary(candidate_roots: Mapping[str, Sequence[Mapping[str, object]]]) -> dict[str, object]:
    summaries: dict[str, object] = {}
    for dataset, rows in candidate_roots.items():
        row_list = list(rows)
        trajectory_ready = [row for row in row_list if row.get("trajectory_action_ready")]
        pretraining_only = [row for row in row_list if row.get("pretraining_only")]
        non_standard = [row for row in row_list if row.get("status") == "candidate_non_standard"]
        candidate_kinds = sorted({str(row.get("candidate_kind", "unknown")) for row in row_list})
        blocked_reason = "none"
        if not trajectory_ready:
            if pretraining_only:
                blocked_reason = "only_pretraining_or_nonstandard_candidates_found"
            elif row_list:
                blocked_reason = "no_standard_trajectory_action_candidate_found"
            else:
                blocked_reason = "no_candidate_roots_found"
        summaries[dataset] = {
            "candidate_count": len(row_list),
            "standard_root_found": bool(trajectory_ready),
            "trajectory_action_ready_candidates": len(trajectory_ready),
            "pretraining_only_candidates": len(pretraining_only),
            "non_standard_candidates": len(non_standard),
            "candidate_kinds": candidate_kinds,
            "blocked_reason": blocked_reason,
        }
    return summaries


def _p2_dataset_ready(dataset: str, summary: Mapping[str, object]) -> bool:
    if not summary.get("exists") or not summary.get("sample_entries"):
        return False
    root_path = Path(str(summary["path"]))
    if dataset == "argoverse2":
        return bool(_av2_split_dirs(root_path))
    if dataset == "nuplan":
        return (
            _has_files(root_path, "**/*.db")
            or _has_files(root_path, "**/*.pkl")
            or _has_files(root_path, "**/*.parquet")
        )
    if dataset == "kitti360":
        return all((root_path / child).exists() for child in KITTI360_REQUIRED_DIRS)
    if dataset == "pandaset":
        return any((child / "camera").exists() and (child / "meta").exists() for child in root_path.iterdir())
    return bool(summary.get("sample_entries"))


def audit_p2_py123d_inputs(
    env: Mapping[str, str] | None = None,
    *,
    installed_modules: set[str] | None = None,
    candidate_search_roots: Sequence[str | Path] = (),
    candidate_max_depth: int = 5,
) -> dict[str, object]:
    """Return a shallow readiness report for P2 py123d-backed dataset roots."""
    source_env = env or os.environ
    datasets = {
        dataset: {
            "env": env_key,
            **_root_summary(source_env.get(env_key)),
        }
        for dataset, env_key in P2_PY123D_DATASETS.items()
    }
    py123d_current_python = _module_installed("py123d", installed_modules)
    py123d_python_configured = bool(source_env.get("PY123D_PYTHON"))
    conversion_environment_ready = py123d_current_python or py123d_python_configured
    existing = [dataset for dataset, summary in datasets.items() if _p2_dataset_ready(dataset, summary)]
    missing = [dataset for dataset, summary in datasets.items() if not _p2_dataset_ready(dataset, summary)]
    issues: list[str] = []
    if missing:
        issues.append("missing_p2_dataset_roots")
    if not conversion_environment_ready:
        issues.append("missing_py123d_conversion_environment")
    payload: dict[str, object] = {
        "datasets": datasets,
        "ready_datasets": existing,
        "missing_datasets": missing,
        "all_dataset_roots_ready": not missing,
        "py123d_current_python": py123d_current_python,
        "py123d_python_configured": py123d_python_configured,
        "conversion_environment_ready": conversion_environment_ready,
        "trainability_ready": bool(existing and conversion_environment_ready),
        "issues": issues,
    }
    if candidate_search_roots:
        candidate_roots = locate_p2_candidate_roots(
            candidate_search_roots,
            max_depth=candidate_max_depth,
        )
        payload["candidate_roots"] = candidate_roots
        payload["candidate_summary"] = _candidate_root_summary(candidate_roots)
        payload["pretraining_only_candidate_count"] = sum(
            1
            for rows in candidate_roots.values()
            for row in rows
            if row.get("pretraining_only")
        )
    return payload


def audit_dwc_gate_inputs(
    *,
    env: Mapping[str, str] | None = None,
    installed_modules: set[str] | None = None,
    candidate_search_roots: Sequence[str | Path] = (),
    candidate_max_depth: int = 5,
) -> dict[str, object]:
    source_env = env or os.environ
    waymo = audit_waymo_e2e_inputs(
        source_env.get("DWC_WAYMO_E2E_ROOT"),
        installed_modules=installed_modules,
    )
    navsim = audit_navsim_inputs(
        dataset_root=source_env.get("DWC_OPENSCENE_ROOT"),
        package_root=source_env.get("DWC_OPENSCENE_PACKAGE_ROOT"),
        devkit_root=source_env.get("NAVSIM_DEVKIT_ROOT"),
        metric_cache=source_env.get("NAVSIM_METRIC_CACHE"),
    )
    p2_py123d = audit_p2_py123d_inputs(
        source_env,
        installed_modules=installed_modules,
        candidate_search_roots=candidate_search_roots,
        candidate_max_depth=candidate_max_depth,
    )
    return {
        "gates": {
            "navsim": navsim,
            "p2_py123d": p2_py123d,
            "waymo_e2e": waymo,
        }
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit DWC gate inputs without scanning large dataset roots.")
    parser.add_argument("--waymo-root", help="Mounted Waymo E2E root.")
    parser.add_argument("--openscene-root", help="Extracted NAVSIM/OpenScene root.")
    parser.add_argument("--openscene-package-root", help="Package-only NAVSIM/OpenScene root.")
    parser.add_argument("--navsim-devkit-root", help="NAVSIM devkit checkout root.")
    parser.add_argument("--navsim-metric-cache", help="NAVSIM metric_cache directory.")
    parser.add_argument("--av2-root", help="Mounted Argoverse 2 root.")
    parser.add_argument("--nuplan-root", help="Mounted nuPlan root.")
    parser.add_argument("--kitti360-root", help="Mounted KITTI-360 root.")
    parser.add_argument("--pandaset-root", help="Mounted PandaSet root.")
    parser.add_argument("--py123d-python", help="Optional Python interpreter used for py123d conversion.")
    parser.add_argument(
        "--candidate-search-root",
        action="append",
        default=[],
        help="Optional shallow root to scan for AV2/KITTI-360 candidates.",
    )
    parser.add_argument("--candidate-max-depth", type=int, default=5)
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if args.waymo_root:
        env["DWC_WAYMO_E2E_ROOT"] = args.waymo_root
    if args.openscene_root:
        env["DWC_OPENSCENE_ROOT"] = args.openscene_root
    if args.openscene_package_root:
        env["DWC_OPENSCENE_PACKAGE_ROOT"] = args.openscene_package_root
    if args.navsim_devkit_root:
        env["NAVSIM_DEVKIT_ROOT"] = args.navsim_devkit_root
    if args.navsim_metric_cache:
        env["NAVSIM_METRIC_CACHE"] = args.navsim_metric_cache
    if args.av2_root:
        env["DWC_AV2_ROOT"] = args.av2_root
    if args.nuplan_root:
        env["DWC_NUPLAN_ROOT"] = args.nuplan_root
    if args.kitti360_root:
        env["DWC_KITTI360_ROOT"] = args.kitti360_root
    if args.pandaset_root:
        env["DWC_PANDASET_ROOT"] = args.pandaset_root
    if args.py123d_python:
        env["PY123D_PYTHON"] = args.py123d_python

    payload = audit_dwc_gate_inputs(
        env=env,
        candidate_search_roots=args.candidate_search_root,
        candidate_max_depth=args.candidate_max_depth,
    )
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
