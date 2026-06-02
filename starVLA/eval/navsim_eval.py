"""NAVSIM fixture eval adapter.

This module intentionally reports a fixture open-loop proxy. It is not NAVSIM
PDMS/EPDMS until wired to the official NAVSIM evaluator.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from starVLA.eval.metrics import open_loop_oracle_metrics

Runner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True)
class NavsimOfficialEvalConfig:
    """Configuration for invoking the official NAVSIM evaluation entrypoint."""

    devkit_root: str | Path
    agent_config: str
    output_dir: str | Path
    python_executable: str | Path = "python"
    dataset_root: str | Path | None = None
    exp_root: str | Path | None = None
    experiment_name: str = "starvla_navsim_eval"
    entrypoint_relative_path: str = "navsim/planning/script/run_pdm_score.py"
    train_test_split: str = "navhard_two_stage"
    metric_cache_path: str | Path | None = None
    synthetic_sensor_path: str | Path | None = None
    synthetic_scenes_path: str | Path | None = None
    metrics_path: str | Path | None = None
    extra_overrides: Sequence[str] = ()


@dataclass(frozen=True)
class NavsimOfficialEvalResult:
    """Result from a NAVSIM official-script invocation."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    metric_scope: str
    metrics: Mapping[str, object]
    environment: Mapping[str, str]


def _official_entrypoint_path(config: NavsimOfficialEvalConfig) -> Path:
    return Path(config.devkit_root) / config.entrypoint_relative_path


def _derived_sensor_path(config: NavsimOfficialEvalConfig) -> Path | None:
    if config.synthetic_sensor_path is not None:
        return Path(config.synthetic_sensor_path)
    if config.dataset_root is None:
        return None
    return Path(config.dataset_root) / config.train_test_split / "sensor_blobs"


def _derived_scene_path(config: NavsimOfficialEvalConfig) -> Path | None:
    if config.synthetic_scenes_path is not None:
        return Path(config.synthetic_scenes_path)
    if config.dataset_root is None:
        return None
    return Path(config.dataset_root) / config.train_test_split / "synthetic_scene_pickles"


def build_navsim_official_command(config: NavsimOfficialEvalConfig) -> tuple[str, ...]:
    """Build a NAVSIM official evaluation command without importing NAVSIM."""
    entrypoint_path = _official_entrypoint_path(config)
    if not entrypoint_path.exists():
        raise FileNotFoundError(f"NAVSIM official evaluation entrypoint not found: {entrypoint_path}")

    command = [
        str(config.python_executable),
        str(entrypoint_path),
        f"agent={config.agent_config}",
        f"experiment_name={config.experiment_name}",
        f"train_test_split={config.train_test_split}",
        f"output_dir={Path(config.output_dir)}",
    ]
    if config.metric_cache_path is not None:
        command.append(f"metric_cache_path={Path(config.metric_cache_path)}")
    sensor_path = _derived_sensor_path(config)
    if sensor_path is not None:
        command.append(f"synthetic_sensor_path={sensor_path}")
    scenes_path = _derived_scene_path(config)
    if scenes_path is not None:
        command.append(f"synthetic_scenes_path={scenes_path}")
    command.extend(str(value) for value in config.extra_overrides)
    return tuple(command)


def _navsim_environment(config: NavsimOfficialEvalConfig) -> dict[str, str]:
    env: dict[str, str] = {}
    if config.dataset_root is not None:
        env["OPENSCENE_DATA_ROOT"] = str(Path(config.dataset_root))
    if config.exp_root is not None:
        env["NAVSIM_EXP_ROOT"] = str(Path(config.exp_root))
    env["NAVSIM_DEVKIT_ROOT"] = str(Path(config.devkit_root))
    existing_pythonpath = os.environ.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(Path(config.devkit_root))
        if not existing_pythonpath
        else f"{Path(config.devkit_root)}{os.pathsep}{existing_pythonpath}"
    )
    return env


def _read_official_metrics(metrics_path: str | Path | None) -> dict[str, object]:
    if metrics_path is None:
        return {}
    path = Path(metrics_path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"NAVSIM metrics artifact must be a JSON object: {path}")
    return payload


def run_navsim_official_eval(
    config: NavsimOfficialEvalConfig,
    *,
    runner: Runner = subprocess.run,
) -> NavsimOfficialEvalResult:
    """Invoke the official NAVSIM evaluator through its script entrypoint.

    The NAVSIM devkit stays optional for StarVLA imports. This function only
    requires the devkit when the caller explicitly runs the official gate.
    """
    command = build_navsim_official_command(config)
    navsim_env = _navsim_environment(config)
    run_env = {**os.environ, **navsim_env}
    completed = runner(
        command,
        cwd=str(Path(config.devkit_root)),
        env=run_env,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr or completed.stdout or f"returncode={completed.returncode}"
        raise RuntimeError(f"NAVSIM official evaluation failed: {stderr}")

    metrics = _read_official_metrics(config.metrics_path)
    return NavsimOfficialEvalResult(
        command=tuple(command),
        returncode=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        metric_scope="official_navsim",
        metrics=metrics,
        environment=navsim_env,
    )


def evaluate_navsim_manifest(manifest_path: str | Path, output_path: str | Path | None = None) -> dict[str, object]:
    metrics: dict[str, object] = {
        "benchmark": "navsim",
        "metric_scope": "fixture_open_loop_proxy",
        "pdms": None,
        "epdms": None,
        **open_loop_oracle_metrics(manifest_path),
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metrics
