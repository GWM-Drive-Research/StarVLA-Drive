"""Build pretraining-only canonical manifests from P2 DWC candidates.

The output is intentionally marked ``pretraining_only``. These manifests prove
that perception/world/VQA data can enter StarVLA training, but they must not be
counted as trajectory-action planning SOTA.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from PIL import Image

from starVLA.canonical import CameraFrame, CanonicalDrivingWindow, EgoState, ManifestRecord, TrajectoryTarget
from starVLA.canonical.manifest import write_manifest, write_window

TRAINABILITY_SCOPE = "pretraining_only"
ACTION_DIMS = ("x", "y", "yaw", "velocity", "acceleration", "valid")


def build_p2_pretraining_manifest(
    *,
    dataset: str,
    candidate_root: str | Path,
    output_dir: str | Path,
    candidate_kind: str | None = None,
    split: str = "pretrain",
    limit: int = 1,
    overwrite: bool = False,
) -> int:
    """Export a tiny pretraining-only manifest from AV2 or KITTI-360 candidates."""

    dataset_id = _normalize_dataset(dataset)
    root = Path(candidate_root)
    output = Path(output_dir)
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not root.exists():
        raise FileNotFoundError(f"candidate_root not found: {root}")
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"output_dir already contains files: {output}")

    output.mkdir(parents=True, exist_ok=True)
    records = (
        _build_argoverse2_records(root, output, candidate_kind or "vqa_image_archive", split, limit)
        if dataset_id == "argoverse2"
        else _build_kitti360_records(root, output, candidate_kind or "preprocessed_world_model_features", split, limit)
    )
    records = tuple(records)
    if not records:
        raise FileNotFoundError(f"no supported pretraining candidates found under {root}")

    count = write_manifest(records, output / "manifest.jsonl", overwrite=True)
    _write_summary(output / "build_summary.json", dataset_id, root, candidate_kind, split, count)
    return count


def _build_argoverse2_records(
    root: Path,
    output: Path,
    candidate_kind: str,
    split: str,
    limit: int,
) -> tuple[ManifestRecord, ...]:
    records: list[ManifestRecord] = []
    for archive_path in _iter_tar_files(root):
        if len(records) >= limit:
            break
        payload = _read_vqa_archive(archive_path)
        sample_idx = len(records)
        sample_id = f"argoverse2-pretrain-{sample_idx:06d}"
        image_rel = _save_image(payload["image"], output / "images" / f"{sample_id}.png", output)
        world_targets = {
            "pretraining_task": "vqa",
            "question_text": payload.get("question_text", ""),
            "answer_text": payload.get("answer_text", ""),
            "source_archive": str(archive_path),
            "source_image_member": payload.get("image_member", ""),
        }
        window = _make_pretraining_window(
            dataset="argoverse2",
            split=split,
            scene_id=archive_path.stem,
            sample_id=sample_id,
            image_rel=image_rel,
            navigation_text=str(payload.get("question_text", "")),
            candidate_kind=candidate_kind,
            world_targets=world_targets,
        )
        window_rel = _write_window_record(window, output)
        records.append(_make_manifest_record(window, window_rel, candidate_kind, world_targets))
    return tuple(records)


def _build_kitti360_records(
    root: Path,
    output: Path,
    candidate_kind: str,
    split: str,
    limit: int,
) -> tuple[ManifestRecord, ...]:
    records: list[ManifestRecord] = []
    for feature_path in _iter_feature_files(root):
        if len(records) >= limit:
            break
        sample_idx = len(records)
        sample_id = f"kitti360-pretrain-{sample_idx:06d}"
        image_rel = _save_placeholder_image(output / "images" / f"{sample_id}.png", output)
        world_targets = _feature_world_targets(feature_path)
        world_targets.update(
            {
                "source_file": str(feature_path),
                "candidate_kind": candidate_kind,
            }
        )
        window = _make_pretraining_window(
            dataset="kitti360",
            split=split,
            scene_id=feature_path.parent.name or "kitti360-pretrain",
            sample_id=sample_id,
            image_rel=image_rel,
            navigation_text="pretrain world/perception representation",
            candidate_kind=candidate_kind,
            world_targets=world_targets,
        )
        window_rel = _write_window_record(window, output)
        records.append(_make_manifest_record(window, window_rel, candidate_kind, world_targets))
    return tuple(records)


def _normalize_dataset(dataset: str) -> str:
    normalized = dataset.strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "av2": "argoverse2",
        "argoverse2": "argoverse2",
        "kitti360": "kitti360",
    }
    if normalized not in aliases:
        raise ValueError("dataset must be one of: argoverse2, av2, kitti360")
    return aliases[normalized]


def _make_pretraining_window(
    *,
    dataset: str,
    split: str,
    scene_id: str,
    sample_id: str,
    image_rel: str,
    navigation_text: str,
    candidate_kind: str,
    world_targets: Mapping[str, Any],
) -> CanonicalDrivingWindow:
    target = TrajectoryTarget(
        values=np.zeros((1, len(ACTION_DIMS)), dtype=np.float32),
        mask=np.array([False], dtype=np.bool_),
        dimensions=ACTION_DIMS,
    )
    return CanonicalDrivingWindow(
        dataset=dataset,
        split=split,
        scene_id=scene_id,
        sample_id=sample_id,
        timestamp_ns=0,
        cameras=(CameraFrame(name="front", image_path=image_rel),),
        ego=EgoState(pose_xy_yaw=np.zeros(3, dtype=np.float32), velocity_mps=0.0),
        target=target,
        navigation_text=navigation_text,
        world_targets={
            **dict(world_targets),
            "trainability_scope": TRAINABILITY_SCOPE,
            "trajectory_action_ready": False,
        },
        metadata={
            "trainability_scope": TRAINABILITY_SCOPE,
            "trajectory_action_ready": False,
            "candidate_kind": candidate_kind,
            "pretraining_task": world_targets.get("pretraining_task", ""),
        },
    )


def _make_manifest_record(
    window: CanonicalDrivingWindow,
    window_rel: str,
    candidate_kind: str,
    world_targets: Mapping[str, Any],
) -> ManifestRecord:
    return ManifestRecord(
        sample_id=window.sample_id,
        dataset=window.dataset,
        split=window.split,
        scene_id=window.scene_id,
        timestamp_ns=window.timestamp_ns,
        window_path=window_rel,
        sensor_paths={"front": window.cameras[0].image_path or ""},
        metadata={
            "trainability_scope": TRAINABILITY_SCOPE,
            "trajectory_action_ready": False,
            "candidate_kind": candidate_kind,
            "pretraining_task": world_targets.get("pretraining_task", ""),
        },
        action_horizon=window.action_horizon,
        action_dim=window.action_dim,
    )


def _write_window_record(window: CanonicalDrivingWindow, output: Path) -> str:
    window_path = output / "windows" / f"{window.sample_id}.json"
    write_window(window, window_path, overwrite=True)
    return _relative_to(window_path, output)


def _read_vqa_archive(path: Path) -> dict[str, Any]:
    question_text = ""
    answer_text = ""
    image_payload: bytes | None = None
    image_member = ""
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = member.name.lower()
            if not question_text and "question" in name and name.endswith(".txt"):
                question_text = _read_tar_text(archive, member)
            elif not answer_text and "answer" in name and name.endswith(".txt"):
                answer_text = _read_tar_text(archive, member)
            elif image_payload is None and _is_image_name(name):
                extracted = archive.extractfile(member)
                if extracted is not None:
                    image_payload = extracted.read()
                    image_member = member.name
            if image_payload is not None and question_text and answer_text:
                break
    if image_payload is None:
        raise FileNotFoundError(f"archive has no supported image member: {path}")
    return {
        "image": Image.open(io.BytesIO(image_payload)).convert("RGB"),
        "image_member": image_member,
        "question_text": question_text,
        "answer_text": answer_text,
    }


def _read_tar_text(archive: tarfile.TarFile, member: tarfile.TarInfo) -> str:
    extracted = archive.extractfile(member)
    if extracted is None:
        return ""
    return extracted.read().decode("utf-8", errors="replace").strip()


def _feature_world_targets(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        numeric = np.asarray(array[: min(int(array.shape[0]), 1024)] if array.ndim else array, dtype=np.float32)
        return {
            "pretraining_task": "world_feature_summary",
            "feature_shape": list(array.shape),
            "feature_dtype": str(array.dtype),
            "feature_mean": float(np.nanmean(numeric)) if numeric.size else 0.0,
            "feature_std": float(np.nanstd(numeric)) if numeric.size else 0.0,
        }
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            keys = sorted(archive.files)
            first = archive[keys[0]] if keys else np.asarray([], dtype=np.float32)
            return {
                "pretraining_task": "world_feature_summary",
                "feature_keys": keys,
                "feature_shape": list(first.shape),
                "feature_dtype": str(first.dtype),
            }
    return {
        "pretraining_task": "pointcloud_segmentation",
        "artifact_name": path.name,
        "artifact_size_bytes": path.stat().st_size,
    }


def _save_image(image: Image.Image, path: Path, output: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return _relative_to(path, output)


def _save_placeholder_image(path: Path, output: Path) -> str:
    return _save_image(Image.new("RGB", (8, 8), (96, 96, 96)), path, output)


def _write_summary(
    path: Path,
    dataset: str,
    candidate_root: Path,
    candidate_kind: str | None,
    split: str,
    records: int,
) -> None:
    payload = {
        "format": "starvla_p2_pretraining_manifest_v1",
        "dataset": dataset,
        "candidate_root": str(candidate_root),
        "candidate_kind": candidate_kind,
        "split": split,
        "records": records,
        "trainability_scope": TRAINABILITY_SCOPE,
        "trajectory_action_ready": False,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _iter_tar_files(root: Path) -> Iterable[Path]:
    if root.is_file() and _is_tar_path(root):
        yield root
        return
    for path in _iter_files(root):
        if _is_tar_path(path):
            yield path


def _iter_feature_files(root: Path) -> Iterable[Path]:
    if root.is_file() and _is_feature_path(root):
        yield root
        return
    for path in _iter_files(root):
        if _is_feature_path(path):
            yield path


def _iter_files(root: Path, *, max_files: int = 50_000) -> Iterable[Path]:
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            seen += 1
            if seen > max_files:
                return
            yield Path(dirpath) / filename


def _is_tar_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith((".tar", ".tar.gz", ".tgz"))


def _is_image_name(name: str) -> bool:
    return name.endswith((".jpg", ".jpeg", ".png", ".webp"))


def _is_feature_path(path: Path) -> bool:
    return path.suffix.lower() in {".npy", ".npz", ".parquet"}


def _relative_to(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build P2 pretraining-only StarVLA manifests.")
    parser.add_argument("--dataset", required=True, help="argoverse2, av2, or kitti360")
    parser.add_argument("--candidate-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate-kind")
    parser.add_argument("--split", default="pretrain")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    count = build_p2_pretraining_manifest(
        dataset=args.dataset,
        candidate_root=args.candidate_root,
        output_dir=args.output_dir,
        candidate_kind=args.candidate_kind,
        split=args.split,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps({"output_dir": args.output_dir, "records": count, "status": "pass"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
