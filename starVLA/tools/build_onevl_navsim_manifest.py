"""Build StarVLA canonical manifests from upstream OneVL NAVSIM JSON/JSONL.

The upstream OneVL training release stores NAVSIM examples in ms-swift-style
conversation records. This adapter keeps that source contract visible while
normalizing the trajectory answer, language CoT, and future-image token targets
into ``CanonicalDrivingWindow + ManifestRecord`` artifacts.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from starVLA.canonical import (
    CameraFrame,
    CanonicalDrivingWindow,
    EgoState,
    ManifestRecord,
    TrajectoryTarget,
    write_manifest,
    write_window,
)
from starVLA.model.modules.onevl import parse_onevl_trajectory_text

FORMAT_VERSION = "starvla_onevl_navsim_manifest_builder_v1"


def _iter_json_or_jsonl(path: str | Path) -> Iterator[Mapping[str, Any]]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        if source.suffix.lower() == ".jsonl":
            for line_no, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, Mapping):
                    raise ValueError(f"{source}:{line_no} must contain a JSON object")
                yield payload
            return

        payload = json.load(handle)
    if isinstance(payload, Mapping):
        records = payload.get("data", payload.get("records", payload.get("samples")))
        if records is None:
            yield payload
            return
    else:
        records = payload
    if not isinstance(records, Sequence) or isinstance(records, str | bytes):
        raise ValueError(f"{source} must contain a JSON object or array of objects")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"{source}[{index}] must contain a JSON object")
        yield record


def _messages(record: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    messages = record.get("messages", record.get("conversations", ()))
    if not isinstance(messages, Sequence) or isinstance(messages, str | bytes):
        return ()
    return tuple(message for message in messages if isinstance(message, Mapping))


def _message_content(message: Mapping[str, Any]) -> str:
    value = message.get("content", message.get("value", ""))
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text", item.get("content"))
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _role(message: Mapping[str, Any]) -> str:
    return str(message.get("role", message.get("from", ""))).lower()


def _first_role_content(record: Mapping[str, Any], role_names: set[str]) -> str:
    for message in _messages(record):
        if _role(message) in role_names:
            content = _message_content(message).strip()
            if content:
                return content
    return ""


def _assistant_answer(record: Mapping[str, Any]) -> str:
    for key in ("response", "answer", "assistant", "gt_answer", "output"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return _first_role_content(record, {"assistant", "gpt"})


def _user_prompt(record: Mapping[str, Any]) -> str:
    for key in ("prompt", "question", "instruction", "query"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return _first_role_content(record, {"user", "human"})


def _image_paths(record: Mapping[str, Any]) -> tuple[str, ...]:
    raw_images = record.get("images", record.get("image", record.get("image_paths", ())))
    if isinstance(raw_images, str):
        return (raw_images,)
    if not isinstance(raw_images, Sequence):
        return ()
    paths = []
    for item in raw_images:
        if isinstance(item, str):
            paths.append(item)
        elif isinstance(item, Mapping):
            value = item.get("path", item.get("image_path"))
            if isinstance(value, str):
                paths.append(value)
    return tuple(paths)


def _numeric_field(record: Mapping[str, Any], keys: Sequence[str], prompt: str, pattern: str) -> float:
    for key in keys:
        value = record.get(key)
        if isinstance(value, int | float):
            return float(value)
        if isinstance(value, Sequence) and not isinstance(value, str | bytes) and value:
            first = value[0]
            if isinstance(first, int | float):
                return float(first)
    match = re.search(pattern, prompt, flags=re.IGNORECASE)
    if not match:
        return 0.0
    return float(match.group(1))


def _timestamp_ns(record: Mapping[str, Any], index: int) -> int:
    for key in ("timestamp_ns", "timestamp", "time_ns"):
        value = record.get(key)
        if isinstance(value, int):
            return max(value, 0)
        if isinstance(value, float):
            return max(int(value * 1_000_000_000), 0)
    return index


def _sample_id(record: Mapping[str, Any], index: int) -> str:
    for key in ("sample_id", "token", "id", "uid"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().replace("/", "_")
    return f"onevl_navsim_{index:06d}"


def _scene_id(record: Mapping[str, Any]) -> str:
    for key in ("scene_id", "scene_token", "log_name", "scene"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().replace("/", "_")
    return "onevl_navsim_scene"


def _first_text(record: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _target_dimensions(action_dim: int) -> tuple[str, ...]:
    base = ("x", "y", "yaw", "velocity", "acceleration", "valid")
    if action_dim <= len(base):
        return base[:action_dim]
    return (*base, *(f"dim_{index}" for index in range(len(base), action_dim)))


def _resolve_image_path(image_path: str, image_root: Path | None) -> str:
    candidate = Path(image_path)
    if candidate.is_absolute() or image_root is None:
        return str(candidate)
    return str(image_root / candidate)


def _output_relative(path: str, output_dir: Path) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        return str(candidate)
    try:
        return str(candidate.relative_to(output_dir))
    except ValueError:
        return str(candidate)


def onevl_record_to_window(
    record: Mapping[str, Any],
    *,
    index: int,
    image_root: str | Path | None = None,
    output_dir: str | Path = ".",
    split: str = "train",
    action_horizon: int = 8,
    action_dim: int = 3,
    action_dt_s: float = 0.5,
) -> CanonicalDrivingWindow:
    """Normalize one upstream OneVL conversation record into a canonical window."""

    if action_horizon <= 0 or action_dim <= 0 or action_dt_s <= 0:
        raise ValueError("action_horizon, action_dim, and action_dt_s must be positive")

    prompt = _user_prompt(record)
    answer = _assistant_answer(record)
    if not answer:
        raise ValueError(f"record[{index}] does not contain an assistant trajectory answer")
    trajectory = parse_onevl_trajectory_text(answer, action_dim=action_dim)
    if trajectory.shape[0] < action_horizon:
        raise ValueError(f"record[{index}] has {trajectory.shape[0]} points, expected at least {action_horizon}")
    target_values = trajectory[:action_horizon].astype(np.float32, copy=True)

    images = _image_paths(record)
    if not images:
        raise ValueError(f"record[{index}] does not contain an image path")
    image_root_path = Path(image_root) if image_root is not None else None
    output = Path(output_dir)
    cameras = tuple(
        CameraFrame(
            name=f"CAM_F{camera_index}",
            image_path=_output_relative(_resolve_image_path(image_path, image_root_path), output),
            metadata={"source_image_path": image_path},
        )
        for camera_index, image_path in enumerate(images)
    )

    velocity = _numeric_field(record, ("velocity_mps", "velocity"), prompt, r"velocity:\s*\[?\s*([-+0-9.eE]+)")
    acceleration = _numeric_field(
        record,
        ("acceleration_mps2", "acceleration"),
        prompt,
        r"acceleration:\s*\[?\s*([-+0-9.eE]+)",
    )
    think_steps = _first_text(record, ("think_steps", "language_cot", "reasoning_text", "cot"))
    future_image_tokens = _first_text(
        record,
        ("future_image_tokens", "visual_tokens", "onevl_future_image_tokens"),
    )
    sample_id = _sample_id(record, index)
    return CanonicalDrivingWindow(
        dataset="onevl_navsim",
        split=split,
        scene_id=_scene_id(record),
        sample_id=sample_id,
        timestamp_ns=_timestamp_ns(record, index),
        cameras=cameras,
        ego=EgoState(
            pose_xy_yaw=np.zeros(3, dtype=np.float32),
            velocity_mps=velocity,
            acceleration_mps2=acceleration,
            frame="ego",
        ),
        target=TrajectoryTarget(
            values=target_values,
            mask=np.ones(action_horizon, dtype=np.bool_),
            frame="ego",
            dt_s=action_dt_s,
            dimensions=_target_dimensions(action_dim),
        ),
        navigation_text=prompt,
        world_targets={
            "onevl_future_image_tokens": future_image_tokens,
            "onevl_assistant_answer": answer,
        },
        metadata={
            "source_adapter": "onevl_ms_swift_jsonl",
            "source_format": FORMAT_VERSION,
            "source_index": index,
            "think_steps": think_steps,
            "onevl_prompt": prompt,
        },
    )


def build_onevl_navsim_manifest(
    input_jsonl: str | Path,
    output_dir: str | Path,
    *,
    image_root: str | Path | None = None,
    split: str = "train",
    action_horizon: int = 8,
    action_dim: int = 3,
    action_dt_s: float = 0.5,
    limit: int | None = None,
    overwrite: bool = False,
) -> int:
    """Build a manifest from OneVL NAVSIM records and return written rows."""

    output = Path(output_dir)
    window_dir = output / "windows"
    records: list[ManifestRecord] = []
    for index, record in enumerate(_iter_json_or_jsonl(input_jsonl)):
        if limit is not None and len(records) >= limit:
            break
        window = onevl_record_to_window(
            record,
            index=index,
            image_root=image_root,
            output_dir=output,
            split=split,
            action_horizon=action_horizon,
            action_dim=action_dim,
            action_dt_s=action_dt_s,
        )
        window_path = window_dir / f"{window.sample_id}.json"
        write_window(window, window_path, overwrite=overwrite)
        records.append(
            ManifestRecord(
                sample_id=window.sample_id,
                dataset=window.dataset,
                split=window.split,
                scene_id=window.scene_id,
                timestamp_ns=window.timestamp_ns,
                window_path=str(window_path.relative_to(output)),
                sensor_paths={camera.name: camera.image_path or "" for camera in window.cameras},
                metadata={"source_adapter": "onevl_ms_swift_jsonl"},
                action_horizon=window.action_horizon,
                action_dim=window.action_dim,
            )
        )
    return write_manifest(records, output / "manifest.jsonl", overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA manifest from OneVL NAVSIM JSON/JSONL.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-root")
    parser.add_argument("--split", default="train")
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=3)
    parser.add_argument("--action-dt-s", type=float, default=0.5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    count = build_onevl_navsim_manifest(
        args.input_jsonl,
        args.output_dir,
        image_root=args.image_root,
        split=args.split,
        action_horizon=args.action_horizon,
        action_dim=args.action_dim,
        action_dt_s=args.action_dt_s,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps({"format": FORMAT_VERSION, "records": count}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
