"""StarVLA bridge for upstream OneVL inference artifacts.

This module keeps the public OneVL inference path executable from StarVLA:

1. export ``CanonicalDrivingWindow`` manifests into the JSON format consumed by
   ``third_party/onevl/infer_onevl.py``;
2. build the exact upstream command with NAVSIM/MLP-head defaults;
3. normalize upstream prediction JSON back into a StarVLA evidence artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from starVLA.canonical import CanonicalDrivingWindow, read_manifest, read_window
from starVLA.model.modules.onevl import parse_onevl_trajectory_text

FORMAT_VERSION = "starvla_onevl_upstream_inference_v1"
PREFLIGHT_FORMAT_VERSION = "starvla_onevl_inference_preflight_v1"


@dataclass(frozen=True)
class OneVLInferenceExportResult:
    output_path: str
    records: int
    image_base_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_VERSION,
            "output_path": self.output_path,
            "records": self.records,
            "image_base_path": self.image_base_path,
        }


@dataclass(frozen=True)
class OneVLCommandSpec:
    argv: tuple[str, ...]
    env: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {"argv": list(self.argv), "env": dict(self.env)}


@dataclass(frozen=True)
class OneVLPredictionConversionResult:
    output_path: str
    records: int
    invalid: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT_VERSION,
            "output_path": self.output_path,
            "records": self.records,
            "invalid": self.invalid,
        }


def _resolve_window_path(manifest_path: Path, window_path: str) -> Path:
    candidate = Path(window_path)
    return candidate if candidate.is_absolute() else manifest_path.parent / candidate


def _format_waypoint(point: Sequence[float], *, decimals: int = 2) -> str:
    return "[" + ", ".join(f"{float(value):.{decimals}f}" for value in point) + "]"


def format_onevl_gt(target: np.ndarray, *, decimals: int = 2) -> str:
    """Format target waypoints like OneVL NAVSIM ``GT`` strings."""

    values = np.asarray(target, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"OneVL target must be non-empty [T, D], got {values.shape}")
    return ", ".join(_format_waypoint(row, decimals=decimals) for row in values)


def _historical_trajectory_text(window: CanonicalDrivingWindow) -> str:
    if window.ego_history_xy_yaw is None or window.ego_history_xy_yaw.shape[0] == 0:
        return "[]"
    history = np.asarray(window.ego_history_xy_yaw, dtype=np.float32)[-3:, :3]
    return "[" + ", ".join(_format_waypoint(row, decimals=2) for row in history) + "]"


def onevl_prompt_from_window(
    window: CanonicalDrivingWindow,
    *,
    answer_horizon: int,
    action_dim: int,
) -> str:
    """Render the upstream NAVSIM-style OneVL prompt for one canonical window."""

    if action_dim < 3:
        raise ValueError("OneVL NAVSIM prompts require at least x/y/heading action dimensions")
    command = (window.navigation_text or str(window.metadata.get("command", "MOVE FORWARD"))).upper()
    return (
        f"<image> is the front view. Command: {command}. "
        f"Velocity: [{window.ego.velocity_mps:.2f}, 0.00]. "
        f"Acceleration: [{window.ego.acceleration_mps2:.2f}, 0.00]. "
        f"Historical trajectory: {_historical_trajectory_text(window)}. "
        "Output the reasoning in <think></think> and the predicted trajectory in <answer></answer>. "
        "For the content in <answer></answer>, Only generate the predicted future waypoints in pure text format: "
        f"[x_1, y_1, heading_1], [x_2, y_2, heading_2], ..., [x_{answer_horizon}, y_{answer_horizon}, heading_{answer_horizon}]. "
        f"Output exactly {answer_horizon} waypoints in the format [x, y, heading], with numbers in decimal form "
        "and exactly 2 digits after the decimal point. Separate waypoints using comma. "
        "Do not include extra text, brackets, or invalid values. The output must strictly follow this structure."
    )


def _camera_image_for_upstream(
    window: CanonicalDrivingWindow,
    *,
    manifest_root: Path,
    image_base_path: Path | None,
) -> str:
    camera = window.cameras[0]
    if camera.image_path is None:
        raise ValueError(f"window {window.sample_id} first camera has no image_path")
    image_path = Path(camera.image_path)
    if not image_path.is_absolute():
        return str(image_path)
    if image_base_path is not None:
        try:
            return str(image_path.relative_to(image_base_path))
        except ValueError:
            pass
    try:
        return str(image_path.relative_to(manifest_root))
    except ValueError:
        return str(image_path)


def export_onevl_inference_set(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    image_base_path: str | Path | None = None,
    action_horizon: int | None = None,
    action_dim: int = 3,
    limit: int | None = None,
    overwrite: bool = False,
) -> OneVLInferenceExportResult:
    """Write an upstream OneVL inference JSON set from a StarVLA manifest."""

    if action_dim < 3:
        raise ValueError("action_dim must be at least 3 for OneVL NAVSIM inference")
    manifest = Path(manifest_path)
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"OneVL inference set already exists: {output}")

    manifest_root = manifest.parent
    image_base = Path(image_base_path) if image_base_path is not None else manifest_root
    records = read_manifest(manifest)
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if limit is not None and len(rows) >= limit:
            break
        if record.window_path is None:
            raise ValueError(f"manifest record {record.sample_id} has no window_path")
        window = read_window(_resolve_window_path(manifest, record.window_path))
        horizon = action_horizon or window.action_horizon
        if window.target.values.shape[0] < horizon:
            raise ValueError(f"window {window.sample_id} has {window.action_horizon} target steps, need {horizon}")
        if window.target.values.shape[1] < action_dim:
            raise ValueError(f"window {window.sample_id} has action_dim={window.action_dim}, need {action_dim}")
        target = np.asarray(window.target.values[:horizon, :action_dim], dtype=np.float32)
        gt = format_onevl_gt(target)
        image_path = _camera_image_for_upstream(window, manifest_root=manifest_root, image_base_path=image_base)
        rows.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": onevl_prompt_from_window(window, answer_horizon=horizon, action_dim=action_dim),
                    },
                    {"role": "assistant", "content": f"[{gt}]"},
                ],
                "images": [image_path],
                "solution": "",
                "GT": gt,
                "idx": index,
                "sample_id": window.sample_id,
                "scene_id": window.scene_id,
                "timestamp_ns": window.timestamp_ns,
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OneVLInferenceExportResult(str(output), len(rows), str(image_base))


def check_onevl_inference_inputs(
    *,
    repo_root: str | Path = ".",
    model_path: str | Path,
    manifest_path: str | Path,
    image_base_path: str | Path,
    navsim_ref_json: str | Path,
    test_set_path: str | Path | None = None,
    python: str = "python3",
    max_rows: int = 32,
    action_horizon: int = 8,
    action_dim: int = 3,
) -> dict[str, Any]:
    """Preflight upstream OneVL inference inputs before launching a GPU job."""

    root = Path(repo_root)
    upstream_script = root / "third_party" / "onevl" / "infer_onevl.py"
    model = _resolve_path(root, model_path)
    manifest = _resolve_path(root, manifest_path)
    image_base = _resolve_path(root, image_base_path)
    navsim_ref = _resolve_path(root, navsim_ref_json)
    test_set = _resolve_path(root, test_set_path) if test_set_path is not None else None
    checks = {
        "upstream_infer_script_exists": upstream_script.exists(),
        "model_path_exists": model.exists(),
        "manifest_path_exists": manifest.exists(),
        "image_base_path_exists": image_base.exists(),
        "navsim_ref_json_exists": navsim_ref.exists(),
    }
    if test_set is not None:
        checks["test_set_path_exists"] = test_set.exists()
    issues = [f"missing {name}" for name, ok in checks.items() if not ok]
    manifest_check = _check_inference_manifest(
        manifest,
        image_base_path=image_base,
        max_rows=max_rows,
        action_horizon=action_horizon,
        action_dim=action_dim,
    )
    if manifest_check["invalid_rows"]:
        issues.append(f"invalid manifest rows: {manifest_check['invalid_rows']}")
    test_set_check = _check_upstream_test_set_images(test_set, image_base_path=image_base, max_rows=max_rows)
    if test_set_check["invalid_rows"]:
        issues.append(f"invalid upstream test-set rows: {test_set_check['invalid_rows']}")
    navsim_ref_check = _check_navsim_ref_json(navsim_ref)
    if not navsim_ref_check["ok"]:
        issues.append("invalid navsim_ref_json")
    infer_help = _check_infer_help(upstream_script, python=python)
    if not infer_help["ok"]:
        issues.append("infer_onevl.py help/import failed")
    return {
        "format": PREFLIGHT_FORMAT_VERSION,
        "status": "passed" if not issues else "blocked",
        "repo_root": str(root),
        "upstream_infer_script": str(upstream_script),
        "model_path": str(model),
        "manifest_path": str(manifest),
        "image_base_path": str(image_base),
        "navsim_ref_json": str(navsim_ref),
        "test_set_path": str(test_set) if test_set is not None else None,
        "checks": checks,
        "manifest": manifest_check,
        "test_set": test_set_check,
        "navsim_ref": navsim_ref_check,
        "infer_help": infer_help,
        "issues": issues,
        "claim_boundary": (
            "This preflight validates upstream OneVL inference inputs and imports only. "
            "It is not checkpoint parity, metric, or reproduction evidence."
        ),
    }


def _resolve_path(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _check_upstream_test_set_images(
    test_set: Path | None,
    *,
    image_base_path: Path,
    max_rows: int,
) -> dict[str, Any]:
    if test_set is None:
        return {"enabled": False, "exists": None, "rows_scanned": 0, "valid_rows": 0, "invalid_rows": 0, "invalid_examples": []}
    if not test_set.exists():
        return {"enabled": True, "exists": False, "rows_scanned": 0, "valid_rows": 0, "invalid_rows": 0, "invalid_examples": []}
    try:
        payload = json.loads(test_set.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "enabled": True,
            "exists": True,
            "rows_scanned": 0,
            "valid_rows": 0,
            "invalid_rows": 1,
            "invalid_examples": [{"index": 0, "reason": f"test-set read failed: {exc}"}],
        }
    if not isinstance(payload, list):
        return {
            "enabled": True,
            "exists": True,
            "rows_scanned": 0,
            "valid_rows": 0,
            "invalid_rows": 1,
            "invalid_examples": [{"index": 0, "reason": "test-set must be a JSON list"}],
        }

    valid_rows = 0
    invalid_examples: list[dict[str, Any]] = []
    for index, row in enumerate(payload[:max_rows]):
        try:
            images = _images_from_upstream_test_row(row)
            if not images:
                raise ValueError("missing images")
            for image in images:
                image_path = Path(image)
                candidate = image_path if image_path.is_absolute() else image_base_path / image_path
                if not candidate.exists():
                    raise ValueError(f"missing image: {candidate}")
            valid_rows += 1
        except Exception as exc:
            invalid_examples.append({"index": index, "reason": str(exc)})
    return {
        "enabled": True,
        "exists": True,
        "rows_scanned": min(len(payload), max_rows),
        "valid_rows": valid_rows,
        "invalid_rows": len(invalid_examples),
        "invalid_examples": invalid_examples[:10],
    }


def _images_from_upstream_test_row(row: Any) -> list[str]:
    if not isinstance(row, Mapping):
        raise ValueError("row is not an object")
    images = row.get("images")
    if isinstance(images, Sequence) and not isinstance(images, (str, bytes)):
        return [str(item) for item in images if isinstance(item, str) and item]
    image = _image_from_upstream_result(row)
    return [image] if image else []


def _check_inference_manifest(
    manifest: Path,
    *,
    image_base_path: Path,
    max_rows: int,
    action_horizon: int,
    action_dim: int,
) -> dict[str, Any]:
    if not manifest.exists():
        return {"exists": False, "rows_scanned": 0, "valid_rows": 0, "invalid_rows": 0, "invalid_examples": []}
    valid_rows = 0
    invalid_examples: list[dict[str, Any]] = []
    try:
        records = read_manifest(manifest)
    except Exception as exc:
        return {
            "exists": True,
            "rows_scanned": 0,
            "valid_rows": 0,
            "invalid_rows": 1,
            "invalid_examples": [{"line": 0, "reason": f"manifest read failed: {exc}"}],
        }
    for index, record in enumerate(records[:max_rows]):
        try:
            if record.window_path is None:
                raise ValueError("missing window_path")
            window = read_window(_resolve_window_path(manifest, record.window_path))
            if window.target.values.shape[0] < action_horizon:
                raise ValueError(f"target horizon {window.target.values.shape[0]} < {action_horizon}")
            if window.target.values.shape[1] < action_dim:
                raise ValueError(f"action_dim {window.target.values.shape[1]} < {action_dim}")
            image = _camera_image_for_upstream(window, manifest_root=manifest.parent, image_base_path=image_base_path)
            image_path = Path(image)
            candidate = image_path if image_path.is_absolute() else image_base_path / image_path
            if not candidate.exists():
                raise ValueError(f"missing image: {candidate}")
            valid_rows += 1
        except Exception as exc:
            invalid_examples.append({"index": index, "sample_id": record.sample_id, "reason": str(exc)})
    return {
        "exists": True,
        "rows_scanned": min(len(records), max_rows),
        "valid_rows": valid_rows,
        "invalid_rows": len(invalid_examples),
        "invalid_examples": invalid_examples[:10],
    }


def _check_navsim_ref_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"ok": False, "exists": False, "predictions": 0, "error": "missing"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "exists": True, "predictions": 0, "error": str(exc)}
    predictions = payload.get("predictions") if isinstance(payload, Mapping) else None
    return {
        "ok": isinstance(predictions, list),
        "exists": True,
        "predictions": len(predictions) if isinstance(predictions, list) else 0,
        "error": "" if isinstance(predictions, list) else "missing predictions list",
    }


def _check_infer_help(script: Path, *, python: str) -> dict[str, Any]:
    if not script.exists():
        return {"ok": False, "returncode": None, "stdout": "", "stderr": "missing script"}
    proc = subprocess.run([python, str(script), "--help"], check=False, text=True, capture_output=True)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip()[:1000],
        "stderr": _sanitize_local_paths(proc.stderr.strip())[:1000],
    }


def _sanitize_local_paths(text: str) -> str:
    sanitized = text
    for path, replacement in ((Path.cwd(), "${PWD}"), (Path.home(), "${HOME}")):
        raw = str(path)
        if raw:
            sanitized = sanitized.replace(raw, replacement)
    return sanitized


def build_onevl_inference_command(
    *,
    repo_root: str | Path,
    model_path: str | Path,
    test_set_path: str | Path,
    output_path: str | Path,
    image_base_path: str | Path | None = None,
    device: str = "cuda:0",
    python: str = "python3",
    num_latent: int = 2,
    num_latent_vis: int = 4,
    max_new_tokens: int = 1024,
    answer_prefix: str = "[",
    prefix_k: int = 0,
    float_head_type: str | None = "mlp",
    float_head_output_dim: int = 24,
    decoder_explain: bool = False,
    visual_decoder_explain: bool = False,
    aux_visual_condition: bool = False,
    visual_aux_visual_condition: bool = True,
    max_explain_tokens: int = 1024,
    max_visual_tokens: int = 2560,
    env: Mapping[str, str] | None = None,
) -> OneVLCommandSpec:
    """Build the argv/env for upstream ``infer_onevl.py`` with NAVSIM defaults."""

    root = Path(repo_root)
    upstream_root = root / "third_party" / "onevl"
    argv: list[str] = [
        python,
        str(upstream_root / "infer_onevl.py"),
        "--model_path",
        str(model_path),
        "--test_set_path",
        str(test_set_path),
        "--output_path",
        str(output_path),
        "--device",
        device,
        "--num_latent",
        str(num_latent),
        "--num_latent_vis",
        str(num_latent_vis),
        "--max_new_tokens",
        str(max_new_tokens),
        "--answer_prefix",
        answer_prefix,
        "--prefix_k",
        str(prefix_k),
    ]
    if image_base_path:
        argv.extend(["--image_base_path", str(image_base_path)])
    if float_head_type:
        argv.extend(["--float_head_type", float_head_type, "--float_head_output_dim", str(float_head_output_dim)])
    if decoder_explain:
        argv.extend(["--decoder_explain", "--c_thought", str(num_latent), "--max_explain_tokens", str(max_explain_tokens)])
        if aux_visual_condition:
            argv.append("--aux_visual_condition")
    if visual_decoder_explain:
        argv.extend(
            [
                "--visual_decoder_explain",
                "--c_thought_visual",
                str(num_latent_vis),
                "--max_visual_tokens",
                str(max_visual_tokens),
            ]
        )
        if visual_aux_visual_condition:
            argv.append("--visual_aux_visual_condition")

    base_env = dict(os.environ if env is None else env)
    pythonpath = str(upstream_root)
    if base_env.get("PYTHONPATH"):
        pythonpath = pythonpath + ":" + base_env["PYTHONPATH"]
    return OneVLCommandSpec(tuple(argv), {"PYTHONPATH": pythonpath})


def run_onevl_inference(command: OneVLCommandSpec, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Execute a built OneVL inference command."""

    env = dict(os.environ)
    env.update(command.env)
    return subprocess.run(command.argv, check=check, env=env, text=True, capture_output=True)


def _image_from_upstream_result(item: Mapping[str, Any]) -> str:
    messages = item.get("messages", ())
    if isinstance(messages, Sequence) and messages:
        first = messages[0]
        if isinstance(first, Mapping):
            content = first.get("content", ())
            if isinstance(content, Sequence) and not isinstance(content, str | bytes):
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("image"), str):
                        return str(part["image"])
    return ""


def _normalize_image_key(path: str) -> str:
    normalized = path.replace("file://", "")
    navsim_marker = normalized.find("navsim_v")
    if navsim_marker >= 0:
        return normalized[navsim_marker:]
    return normalized


def _image_from_navsim_reference(item: Mapping[str, Any]) -> str:
    messages = item.get("messages", ())
    if isinstance(messages, Sequence) and messages:
        first = messages[0]
        if isinstance(first, Mapping):
            content = first.get("content", ())
            if isinstance(content, Sequence) and not isinstance(content, str | bytes):
                for part in reversed(content):
                    if isinstance(part, Mapping) and isinstance(part.get("image"), str):
                        return _normalize_image_key(str(part["image"]))
    return ""


def _trajectory_from_upstream_item(
    item: Mapping[str, Any],
    *,
    action_dim: int,
    prefer_float_head: bool,
) -> tuple[str, list[list[float]] | None]:
    if prefer_float_head and isinstance(item.get("float_pred"), Sequence):
        try:
            array = np.asarray(item["float_pred"], dtype=float)
        except (TypeError, ValueError):
            array = np.empty((0, action_dim), dtype=float)
        if array.ndim == 2 and array.shape[1] >= action_dim and array.shape[0] > 0:
            return "float_pred", array[:, :action_dim].tolist()
    output_text = item.get("output_text", "")
    if isinstance(output_text, str) and output_text.strip():
        try:
            return "output_text", parse_onevl_trajectory_text(output_text, action_dim=action_dim).tolist()
        except ValueError:
            return "output_text", None
    return "missing", None


def convert_onevl_predictions_to_starvla(
    input_path: str | Path,
    output_path: str | Path,
    *,
    action_dim: int = 3,
    prefer_float_head: bool = True,
) -> OneVLPredictionConversionResult:
    """Convert upstream OneVL prediction JSON into a StarVLA evidence JSON."""

    source = Path(input_path)
    output = Path(output_path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, Sequence) or isinstance(data, Mapping | str | bytes):
        raise ValueError(f"OneVL predictions must be a JSON array: {source}")

    predictions = []
    invalid = 0
    for index, item in enumerate(data):
        if not isinstance(item, Mapping):
            invalid += 1
            continue
        prediction_source, trajectory = _trajectory_from_upstream_item(
            item,
            action_dim=action_dim,
            prefer_float_head=prefer_float_head,
        )
        if trajectory is None:
            invalid += 1
            continue
        predictions.append(
            {
                "index": index,
                "image": _image_from_upstream_result(item),
                "source": prediction_source,
                "trajectory": trajectory,
                "latency": item.get("float_head_latency", item.get("latency")),
                "gt": item.get("GT", ""),
            }
        )

    payload = {
        "format": FORMAT_VERSION,
        "input_path": str(source),
        "records": len(predictions),
        "invalid": invalid,
        "predictions": predictions,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return OneVLPredictionConversionResult(str(output), len(predictions), invalid)


def convert_onevl_predictions_to_navsim_eval(
    input_path: str | Path,
    ref_path: str | Path,
    output_path: str | Path,
    *,
    action_dim: int = 3,
    prefer_float_head: bool = True,
    is_cot: bool = False,
) -> OneVLPredictionConversionResult:
    """Replace NAVSIM reference ``pre_traj`` values with OneVL predictions.

    This mirrors ``third_party/onevl/output/navsim/convert_to_eval.py`` while
    also supporting the released MLP-head ``float_pred`` field.
    """

    source = Path(input_path)
    reference = Path(ref_path)
    output = Path(output_path)
    input_data = json.loads(source.read_text(encoding="utf-8"))
    ref_data = json.loads(reference.read_text(encoding="utf-8"))
    if not isinstance(input_data, Sequence) or isinstance(input_data, Mapping | str | bytes):
        raise ValueError(f"OneVL predictions must be a JSON array: {source}")
    predictions = ref_data.get("predictions") if isinstance(ref_data, Mapping) else None
    if not isinstance(predictions, Sequence) or isinstance(predictions, str | bytes):
        raise ValueError(f"NAVSIM reference must contain predictions array: {reference}")

    image_to_traj: dict[str, list[list[float]]] = {}
    invalid = 0
    for item in input_data:
        if not isinstance(item, Mapping):
            invalid += 1
            continue
        if is_cot and isinstance(item.get("output_text"), str) and "</think>" in item["output_text"]:
            item = {**item, "output_text": item["output_text"].split("</think>", 1)[1]}
        _, trajectory = _trajectory_from_upstream_item(
            item,
            action_dim=action_dim,
            prefer_float_head=prefer_float_head,
        )
        image = _normalize_image_key(_image_from_upstream_result(item))
        if not image or trajectory is None:
            invalid += 1
            continue
        image_to_traj[image] = trajectory

    matched = 0
    for item in predictions:
        if not isinstance(item, Mapping):
            invalid += 1
            continue
        image = _image_from_navsim_reference(item)
        trajectory = image_to_traj.get(image)
        if trajectory is None:
            invalid += 1
            continue
        item["pre_traj"] = trajectory
        matched += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(ref_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OneVLPredictionConversionResult(str(output), matched, invalid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bridge StarVLA manifests and upstream OneVL inference.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export-set")
    export_parser.add_argument("--manifest", required=True)
    export_parser.add_argument("--output", required=True)
    export_parser.add_argument("--image-base-path")
    export_parser.add_argument("--action-horizon", type=int)
    export_parser.add_argument("--action-dim", type=int, default=3)
    export_parser.add_argument("--limit", type=int)
    export_parser.add_argument("--overwrite", action="store_true")

    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--repo-root", default=".")
    preflight_parser.add_argument("--model-path", required=True)
    preflight_parser.add_argument("--manifest", required=True)
    preflight_parser.add_argument("--image-base-path", required=True)
    preflight_parser.add_argument("--navsim-ref-json", required=True)
    preflight_parser.add_argument("--test-set-path")
    preflight_parser.add_argument("--python", default="python3")
    preflight_parser.add_argument("--max-rows", type=int, default=32)
    preflight_parser.add_argument("--action-horizon", type=int, default=8)
    preflight_parser.add_argument("--action-dim", type=int, default=3)
    preflight_parser.add_argument("--output-json")

    convert_parser = subparsers.add_parser("convert-predictions")
    convert_parser.add_argument("--input", required=True)
    convert_parser.add_argument("--output", required=True)
    convert_parser.add_argument("--action-dim", type=int, default=3)
    convert_parser.add_argument("--no-prefer-float-head", action="store_true")

    navsim_parser = subparsers.add_parser("convert-navsim-eval")
    navsim_parser.add_argument("--input", required=True)
    navsim_parser.add_argument("--ref", required=True)
    navsim_parser.add_argument("--output", required=True)
    navsim_parser.add_argument("--action-dim", type=int, default=3)
    navsim_parser.add_argument("--no-prefer-float-head", action="store_true")
    navsim_parser.add_argument("--is-cot", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "export-set":
        result = export_onevl_inference_set(
            args.manifest,
            args.output,
            image_base_path=args.image_base_path,
            action_horizon=args.action_horizon,
            action_dim=args.action_dim,
            limit=args.limit,
            overwrite=args.overwrite,
        )
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0
    if args.command == "preflight":
        payload = check_onevl_inference_inputs(
            repo_root=args.repo_root,
            model_path=args.model_path,
            manifest_path=args.manifest,
            image_base_path=args.image_base_path,
            navsim_ref_json=args.navsim_ref_json,
            test_set_path=args.test_set_path,
            python=args.python,
            max_rows=args.max_rows,
            action_horizon=args.action_horizon,
            action_dim=args.action_dim,
        )
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        if args.output_json:
            output = Path(args.output_json)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
        print(json.dumps(payload, sort_keys=True))
        return 0 if payload["status"] == "passed" else 2
    elif args.command == "convert-predictions":
        result = convert_onevl_predictions_to_starvla(
            args.input,
            args.output,
            action_dim=args.action_dim,
            prefer_float_head=not args.no_prefer_float_head,
        )
    else:
        result = convert_onevl_predictions_to_navsim_eval(
            args.input,
            args.ref,
            args.output,
            action_dim=args.action_dim,
            prefer_float_head=not args.no_prefer_float_head,
            is_cot=args.is_cot,
        )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
