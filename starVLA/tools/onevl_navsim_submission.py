"""Convert OneVL NAVSIM eval JSON into an official NAVSIM submission pickle."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_navsim_submission_v1"
PREFLIGHT_FORMAT_VERSION = "starvla_onevl_navsim_eval_preflight_v1"


def read_onevl_navsim_eval_predictions(eval_json: str | Path) -> dict[str, list[list[float]]]:
    """Return ``cur_id -> trajectory`` from OneVL's converted NAVSIM eval JSON."""

    path = Path(eval_json)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("predictions") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"OneVL NAVSIM eval JSON must contain a prediction list: {path}")
    predictions: dict[str, list[list[float]]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"prediction row {index} must be a JSON object")
        cur_id = str(row.get("id", ""))
        if not cur_id:
            raise ValueError(f"prediction row {index} is missing id")
        trajectory = _trajectory_list(row.get("pre_traj"), row_index=index, source=str(path))
        predictions[cur_id] = trajectory
    return predictions


def read_navsim_token_map_csv(token_map_csv: str | Path) -> dict[str, str]:
    """Return ``token -> cur_id`` from a NAVSIM score CSV with OneVL ``cur_id``."""

    path = Path(token_map_csv)
    mapping: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "token" not in (reader.fieldnames or ()) or "cur_id" not in (reader.fieldnames or ()):
            raise ValueError(f"token map CSV must contain token and cur_id columns: {path}")
        for row in reader:
            token = str(row.get("token", "")).strip()
            cur_id = str(row.get("cur_id", "")).strip()
            if not token or token == "average" or not cur_id:
                continue
            mapping[token] = cur_id
    if not mapping:
        raise ValueError(f"token map CSV produced no token mappings: {path}")
    return mapping


def build_onevl_navsim_submission(
    *,
    eval_json: str | Path,
    token_map_csv: str | Path,
    output_pickle: str | Path,
    navsim_devkit_root: str | Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Write NAVSIM official ``submission.pkl`` from OneVL eval predictions."""

    token_to_id = read_navsim_token_map_csv(token_map_csv)
    predictions_by_id, invalid_ids = _read_required_onevl_navsim_eval_predictions(
        eval_json,
        required_ids=set(token_to_id.values()),
        strict=strict,
    )
    output = Path(output_pickle)
    agent_output: dict[str, Any] = {}
    missing_ids: list[str] = []
    for token, cur_id in token_to_id.items():
        trajectory = predictions_by_id.get(cur_id)
        if trajectory is None:
            missing_ids.append(cur_id)
            continue
        agent_output[token] = _navsim_trajectory(trajectory, navsim_devkit_root=navsim_devkit_root)
    if strict and missing_ids:
        examples = ", ".join(missing_ids[:5])
        raise ValueError(f"OneVL eval JSON missing {len(missing_ids)} cur_id predictions, examples: {examples}")

    payload = {
        "first_stage_predictions": [agent_output],
        "second_stage_predictions": [dict(agent_output)],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(payload, handle)

    return {
        "format": FORMAT_VERSION,
        "eval_json": str(eval_json),
        "token_map_csv": str(token_map_csv),
        "output_pickle": str(output),
        "navsim_devkit_root": str(navsim_devkit_root) if navsim_devkit_root is not None else "",
        "prediction_ids": len(predictions_by_id),
        "token_mappings": len(token_to_id),
        "submission_records": len(agent_output),
        "submission_schema": "navsim_two_stage_predictions",
        "missing_ids": missing_ids,
        "invalid_ids": invalid_ids,
        "strict": strict,
        "claim_boundary": (
            "This is an official NAVSIM input artifact only. Metric promotion requires "
            "running NAVSIM run_pdm_score_from_submission.py and collecting its CSV."
        ),
    }


def check_onevl_navsim_official_eval_inputs(
    *,
    eval_json: str | Path,
    token_map_csv: str | Path,
    navsim_devkit_root: str | Path,
    navsim_metric_cache: str | Path,
    eval_python: str = "python",
    base_env: Mapping[str, str] | None = None,
    import_timeout_sec: int = 60,
) -> dict[str, Any]:
    """Check official NAVSIM submission/evaluator prerequisites before a heavy run."""

    eval_path = Path(eval_json)
    token_path = Path(token_map_csv)
    devkit = Path(navsim_devkit_root)
    metric_cache = Path(navsim_metric_cache)
    entrypoint = devkit / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py"
    metric_metadata_csvs = _metric_cache_metadata_csvs(metric_cache)
    metric_cache_tokens = _metric_cache_metadata_tokens(metric_metadata_csvs)
    issues: list[str] = []
    checks = {
        "eval_json_exists": eval_path.exists(),
        "token_map_csv_exists": token_path.exists(),
        "navsim_devkit_root_exists": devkit.exists(),
        "navsim_score_entrypoint_exists": entrypoint.exists(),
        "navsim_metric_cache_exists": metric_cache.exists(),
        "navsim_metric_cache_metadata_csv_exists": bool(metric_metadata_csvs),
    }
    for name, ok in checks.items():
        if not ok:
            issues.append(f"missing {name}")
    if metric_cache.exists() and not metric_metadata_csvs:
        issues.append("missing navsim_metric_cache metadata CSV")

    required_ids: set[str] = set()
    valid_required_predictions = 0
    invalid_ids: list[str] = []
    missing_ids: list[str] = []
    required_tokens: set[str] = set()
    missing_metric_cache_tokens: list[str] = []
    if eval_path.exists() and token_path.exists():
        try:
            token_to_id = read_navsim_token_map_csv(token_path)
            required_tokens = set(token_to_id)
            required_ids = set(token_to_id.values())
            predictions_by_id, invalid_ids = _read_required_onevl_navsim_eval_predictions(
                eval_path,
                required_ids=required_ids,
                strict=False,
            )
            valid_required_predictions = len(predictions_by_id)
            missing_ids = sorted(required_ids - set(predictions_by_id) - set(invalid_ids))
            if missing_ids:
                issues.append(f"missing required eval predictions: {len(missing_ids)}")
            if invalid_ids:
                issues.append(f"invalid required eval predictions: {len(invalid_ids)}")
            if metric_metadata_csvs:
                missing_metric_cache_tokens = sorted(required_tokens - metric_cache_tokens)
                if missing_metric_cache_tokens:
                    issues.append(f"missing navsim_metric_cache tokens: {len(missing_metric_cache_tokens)}")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            issues.append(f"prediction/token-map validation failed: {exc}")

    import_check = _check_navsim_trajectory_import(
        devkit=devkit,
        eval_python=eval_python,
        base_env=base_env,
        timeout_sec=import_timeout_sec,
    )
    if not import_check["ok"]:
        issues.append("NAVSIM Trajectory import failed")

    return {
        "format": PREFLIGHT_FORMAT_VERSION,
        "status": "passed" if not issues else "blocked",
        "eval_json": str(eval_path),
        "token_map_csv": str(token_path),
        "navsim_devkit_root": str(devkit),
        "navsim_metric_cache": str(metric_cache),
        "navsim_metric_cache_metadata_csvs": [str(path) for path in metric_metadata_csvs],
        "navsim_metric_cache_tokens": len(metric_cache_tokens),
        "required_metric_cache_tokens": len(required_tokens),
        "missing_metric_cache_tokens": missing_metric_cache_tokens[:20],
        "missing_metric_cache_tokens_count": len(missing_metric_cache_tokens),
        "navsim_score_entrypoint": str(entrypoint),
        "eval_python": eval_python,
        "import_timeout_sec": import_timeout_sec,
        "checks": checks,
        "trajectory_import": import_check,
        "required_prediction_ids": len(required_ids),
        "valid_required_predictions": valid_required_predictions,
        "missing_ids": missing_ids[:20],
        "missing_ids_count": len(missing_ids),
        "invalid_ids": invalid_ids[:20],
        "invalid_ids_count": len(invalid_ids),
        "issues": issues,
        "claim_boundary": (
            "This preflight only validates official NAVSIM evaluator inputs and imports. "
            "It is not a metric artifact or reproduction claim."
        ),
    }


def _trajectory_list(value: Any, *, row_index: int, source: str) -> list[list[float]]:
    if not isinstance(value, list):
        raise ValueError(f"{source} row {row_index} pre_traj must be a list")
    trajectory: list[list[float]] = []
    for point in value:
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)):
            raise ValueError(f"{source} row {row_index} has an invalid trajectory point")
        if len(point) < 3:
            raise ValueError(f"{source} row {row_index} trajectory points must have x/y/heading")
        trajectory.append([float(point[0]), float(point[1]), float(point[2])])
    if len(trajectory) != 8:
        raise ValueError(f"{source} row {row_index} expected 8 NAVSIM waypoints, got {len(trajectory)}")
    return trajectory


def _read_required_onevl_navsim_eval_predictions(
    eval_json: str | Path,
    *,
    required_ids: set[str],
    strict: bool,
) -> tuple[dict[str, list[list[float]]], list[str]]:
    path = Path(eval_json)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("predictions") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"OneVL NAVSIM eval JSON must contain a prediction list: {path}")
    predictions: dict[str, list[list[float]]] = {}
    invalid_ids: list[str] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"prediction row {index} must be a JSON object")
        cur_id = str(row.get("id", ""))
        if not cur_id:
            raise ValueError(f"prediction row {index} is missing id")
        if cur_id not in required_ids:
            continue
        try:
            predictions[cur_id] = _trajectory_list(row.get("pre_traj"), row_index=index, source=str(path))
        except ValueError:
            invalid_ids.append(cur_id)
            if strict:
                raise
    return predictions, invalid_ids


def _check_navsim_trajectory_import(
    *,
    devkit: Path,
    eval_python: str,
    base_env: Mapping[str, str] | None,
    timeout_sec: int,
) -> dict[str, Any]:
    env = dict(os.environ if base_env is None else base_env)
    pythonpath_parts = [str(devkit)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)
    argv = [
        eval_python,
        "-c",
        "from navsim.common.dataclasses import Trajectory; print(Trajectory.__name__)",
    ]
    try:
        proc = subprocess.run(
            argv,
            check=False,
            text=True,
            capture_output=True,
            env=env,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        return {
            "ok": False,
            "returncode": None,
            "stdout": _sanitize_local_paths(stdout.strip())[-1000:],
            "stderr": f"timed out after {timeout_sec}s",
            "pythonpath_prefix": str(devkit),
        }
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": _sanitize_local_paths(proc.stderr.strip())[-1000:],
        "pythonpath_prefix": str(devkit),
    }


def _metric_cache_metadata_csvs(metric_cache: Path) -> list[Path]:
    metadata_dir = metric_cache / "metadata"
    if not metadata_dir.exists() or not metadata_dir.is_dir():
        return []
    return sorted(path for path in metadata_dir.iterdir() if path.is_file() and path.suffix == ".csv")


def _metric_cache_metadata_tokens(metadata_csvs: Sequence[Path]) -> set[str]:
    tokens: set[str] = set()
    for csv_path in metadata_csvs:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                token = str(row.get("token", "")).strip()
                if token:
                    tokens.add(token)
                    continue
                file_name = str(row.get("file_name", "")).strip()
                if file_name:
                    tokens.add(Path(file_name).parent.name)
    return tokens


def _sanitize_local_paths(text: str) -> str:
    sanitized = text
    for path, replacement in ((Path.cwd(), "${PWD}"), (Path.home(), "${HOME}")):
        raw = str(path)
        if raw:
            sanitized = sanitized.replace(raw, replacement)
    return sanitized


def _navsim_trajectory(
    trajectory: Sequence[Sequence[float]],
    *,
    navsim_devkit_root: str | Path | None = None,
) -> Any:
    _prepend_navsim_devkit_root(navsim_devkit_root)
    try:
        from navsim.common.dataclasses import Trajectory
    except ImportError as exc:  # pragma: no cover - depends on optional official NAVSIM devkit.
        raise RuntimeError("official NAVSIM devkit must be importable to build submission.pkl") from exc
    return Trajectory(_trajectory_array(trajectory))


def _prepend_navsim_devkit_root(navsim_devkit_root: str | Path | None) -> None:
    if navsim_devkit_root is None:
        return
    devkit = Path(navsim_devkit_root)
    if not devkit.exists():
        raise RuntimeError(f"official NAVSIM devkit root does not exist: {devkit}")
    devkit_path = str(devkit)
    if devkit_path not in sys.path:
        sys.path.insert(0, devkit_path)


def _trajectory_array(trajectory: Sequence[Sequence[float]]) -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - keeps public CPU checks usable without NAVSIM deps.
        return [[float(value) for value in point] for point in trajectory]
    return np.asarray(trajectory, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build official NAVSIM submission.pkl from OneVL eval JSON.")
    parser.add_argument("--eval-json")
    parser.add_argument("--token-map-csv")
    parser.add_argument("--output-pickle")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--navsim-devkit-root")
    parser.add_argument("--navsim-metric-cache")
    parser.add_argument("--navsim-eval-python", default="python")
    parser.add_argument("--navsim-import-timeout-sec", type=int, default=60)
    args = parser.parse_args(argv)

    if args.preflight:
        _require_args(args, ("eval_json", "token_map_csv", "navsim_devkit_root", "navsim_metric_cache"))
        payload = check_onevl_navsim_official_eval_inputs(
            eval_json=args.eval_json,
            token_map_csv=args.token_map_csv,
            navsim_devkit_root=args.navsim_devkit_root,
            navsim_metric_cache=args.navsim_metric_cache,
            eval_python=args.navsim_eval_python,
            import_timeout_sec=args.navsim_import_timeout_sec,
        )
    else:
        _require_args(args, ("eval_json", "token_map_csv", "output_pickle"))
        payload = build_onevl_navsim_submission(
            eval_json=args.eval_json,
            token_map_csv=args.token_map_csv,
            output_pickle=args.output_pickle,
            navsim_devkit_root=args.navsim_devkit_root,
            strict=not args.allow_missing,
        )
    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload.get("status", "passed") != "blocked" else 2


def _require_args(args: argparse.Namespace, names: Sequence[str]) -> None:
    missing = [name.replace("_", "-") for name in names if not getattr(args, name)]
    if missing:
        raise SystemExit(f"missing required arguments: {', '.join('--' + name for name in missing)}")


if __name__ == "__main__":
    raise SystemExit(main())
