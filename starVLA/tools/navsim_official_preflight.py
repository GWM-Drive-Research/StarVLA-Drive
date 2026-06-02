"""Preflight the NAVSIM official metric gate without running scoring.

This tool turns the NAVSIM official-eval prerequisites into a machine-readable
artifact. It is intentionally shallow: it checks fixed roots, can install the
StarVLA Hydra agent config, and builds the exact official command template, but
it does not invoke NAVSIM scoring.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starVLA.eval.navsim_eval import NavsimOfficialEvalConfig, build_navsim_official_command
from starVLA.tools.audit_dwc_gate_inputs import audit_navsim_inputs
from starVLA.tools.install_navsim_agent_config import install_navsim_agent_config

FORMAT_VERSION = "starvla_navsim_official_preflight_v1"


@dataclass(frozen=True)
class NavsimOfficialPreflightConfig:
    """Inputs needed to preflight an official NAVSIM metric run."""

    dataset_root: str | Path
    devkit_root: str | Path
    output_dir: str | Path
    metric_cache: str | Path | None = None
    nuplan_maps_root: str | Path | None = None
    package_root: str | Path | None = None
    exp_root: str | Path | None = None
    eval_python: str | Path | None = None
    agent_name: str = "starvla_navsim_agent"
    source_config: str | Path = "examples/NAVSIM/eval_files/starvla_navsim_agent.yaml"
    train_test_split: str = "navhard_two_stage"
    experiment_name: str = "starvla_navsim_eval"
    starvla_agent_config: str | Path | None = None
    starvla_checkpoint: str | Path | None = None
    starvla_device: str = "cuda"
    metric_cache_worker: str = "single_machine_thread_pool"
    metric_cache_use_process_pool: bool = True
    metric_cache_max_workers: int | None = None
    metric_cache_force_recompute: bool = False
    install_agent_config: bool = False
    overwrite_agent_config: bool = False


def build_navsim_official_preflight(
    config: NavsimOfficialPreflightConfig,
    *,
    installed_modules: set[str] | None = None,
) -> dict[str, Any]:
    """Return a public-safe NAVSIM official gate preflight report."""

    audit = audit_navsim_inputs(
        dataset_root=config.dataset_root,
        package_root=config.package_root,
        devkit_root=config.devkit_root,
        metric_cache=config.metric_cache,
    )
    installed_agent_config = _install_agent_config(config)
    command, command_issues = _build_command(config)
    metric_cache = _metric_cache_status(config, audit)
    dependencies = _runtime_dependencies(config, installed_modules=installed_modules)
    issues = [*audit["issues"], *command_issues, *metric_cache.get("issues", []), *dependencies["issues"]]
    official_eval_ready = bool(audit["official_eval_ready"] and not command_issues and not dependencies["issues"])
    runtime_environment = _runtime_environment(config)
    return {
        "format": FORMAT_VERSION,
        "benchmark": "navsim",
        "status": "ready" if official_eval_ready else "blocked",
        "official_eval_ready": official_eval_ready,
        "issues": issues,
        "next_actions": _next_actions(issues),
        "audit": audit,
        "metric_cache": metric_cache,
        "python_dependencies": dependencies,
        "installed_agent_config": str(installed_agent_config) if installed_agent_config is not None else None,
        "command": command,
        "environment": _official_environment(config),
        "runtime_environment": runtime_environment,
        "required_artifacts": (
            "NAVSIM run_pdm_score command log",
            "NAVSIM metrics JSON containing pdms or epdms",
            "StarVLA official benchmark gate JSON with official_claim_ready=true",
        ),
        "claim_boundary": (
            "This preflight proves launch readiness only. It is not a PDMS/EPDMS claim until "
            "run_pdm_score exits and a valid metrics artifact is supplied to official_benchmark_gates."
        ),
    }


def _install_agent_config(config: NavsimOfficialPreflightConfig) -> Path | None:
    if not config.install_agent_config:
        return None
    return install_navsim_agent_config(
        devkit_root=config.devkit_root,
        source_config=config.source_config,
        agent_name=config.agent_name,
        overwrite=config.overwrite_agent_config,
    )


def _build_command(config: NavsimOfficialPreflightConfig) -> tuple[list[str], list[str]]:
    official_config = NavsimOfficialEvalConfig(
        devkit_root=config.devkit_root,
        agent_config=config.agent_name,
        output_dir=config.output_dir,
        python_executable=_official_python(config),
        dataset_root=config.dataset_root,
        exp_root=config.exp_root,
        experiment_name=config.experiment_name,
        train_test_split=config.train_test_split,
        metric_cache_path=config.metric_cache,
        extra_overrides=_extra_overrides(config),
    )
    try:
        return list(build_navsim_official_command(official_config)), []
    except FileNotFoundError as exc:
        return [], [str(exc)]


def _extra_overrides(config: NavsimOfficialPreflightConfig) -> tuple[str, ...]:
    overrides: list[str] = ["worker=sequential"]
    if config.starvla_checkpoint is not None:
        overrides.append(f"agent.checkpoint_path={Path(config.starvla_checkpoint)}")
    return tuple(overrides)


def _official_python(config: NavsimOfficialPreflightConfig) -> str | Path:
    return Path(config.eval_python) if config.eval_python is not None else "python"


def _official_environment(config: NavsimOfficialPreflightConfig) -> dict[str, str]:
    python_path = [str(Path(config.devkit_root))]
    if config.package_root is not None:
        python_path.append(str(Path(config.package_root)))
    env = {
        "OPENSCENE_DATA_ROOT": str(Path(config.dataset_root)),
        "NAVSIM_DEVKIT_ROOT": str(Path(config.devkit_root)),
        "PYTHONPATH": os.pathsep.join(python_path),
    }
    if config.nuplan_maps_root is not None:
        env["NUPLAN_MAPS_ROOT"] = str(Path(config.nuplan_maps_root))
    if config.exp_root is not None:
        env["NAVSIM_EXP_ROOT"] = str(Path(config.exp_root))
    return env


def _runtime_environment(config: NavsimOfficialPreflightConfig) -> dict[str, str]:
    env = {"STARVLA_NAVSIM_DEVICE": config.starvla_device}
    if config.starvla_agent_config is not None:
        env["STARVLA_NAVSIM_AGENT_CONFIG"] = str(config.starvla_agent_config)
    if config.starvla_checkpoint is not None:
        env["STARVLA_NAVSIM_CHECKPOINT"] = str(config.starvla_checkpoint)
    return env


def _next_actions(issues: list[str]) -> list[str]:
    actions: list[str] = []
    if "missing_metric_cache_metadata" in issues:
        actions.append("run_navsim_metric_cache_command")
    if "missing_nuplan_maps_root" in issues or any("nuplan_maps_root" in issue for issue in issues):
        actions.append("set_nuplan_maps_root")
    if any(issue.startswith("missing_python_module:") for issue in issues):
        actions.append("install_navsim_metric_dependencies")
    if any(issue.startswith("navsim_eval_python_") for issue in issues):
        actions.append("create_navsim_python39_eval_env")
    if any(issue.startswith("missing_openscene") or "navsim_logs" in issue for issue in issues):
        actions.append("point_dataset_root_at_extracted_openscene_layout")
    if any("run_pdm_score" in issue or "entrypoint" in issue for issue in issues):
        actions.append("point_devkit_root_at_official_navsim_checkout")
    if not actions:
        actions.append("run_official_navsim_score")
    return actions


def _metric_cache_status(config: NavsimOfficialPreflightConfig, audit: dict[str, Any]) -> dict[str, Any]:
    if config.metric_cache is None:
        return {
            "status": "missing_path",
            "path": None,
            "expected_metadata_dir": None,
            "command": [],
            "environment": _official_environment(config),
            "notes": ["Set NAVSIM_METRIC_CACHE or --metric-cache before running official scoring."],
        }

    cache_path = Path(config.metric_cache)
    metadata_dir = cache_path / "metadata"
    if bool(audit.get("metric_cache_metadata_exists")):
        return {
            "status": "ready",
            "path": str(cache_path),
            "expected_metadata_dir": str(metadata_dir),
            "command": [],
            "environment": _official_environment(config),
            "notes": ["Metric cache metadata exists; official scoring can consume this cache path."],
        }

    command, issues = _build_metric_cache_command(config)
    return {
        "status": "build_command_ready" if not issues else "blocked",
        "path": str(cache_path),
        "expected_metadata_dir": str(metadata_dir),
        "command": command,
        "environment": _official_environment(config),
        "issues": issues,
        "notes": [
            "Run this command from the NAVSIM devkit environment to create metadata before PDMS/EPDMS scoring.",
            "The command uses a local process pool by default and explicitly disables forced recomputation "
            "so interrupted cache runs can resume from existing per-scenario cache files.",
        ],
    }


def _build_metric_cache_command(config: NavsimOfficialPreflightConfig) -> tuple[list[str], list[str]]:
    entrypoint = Path(config.devkit_root) / "navsim/planning/script/run_metric_caching.py"
    issues: list[str] = []
    if not entrypoint.exists():
        issues.append(f"NAVSIM metric caching entrypoint not found: {entrypoint}")
    if config.metric_cache is None:
        issues.append("missing_metric_cache_path")
    if config.nuplan_maps_root is None:
        issues.append("missing_nuplan_maps_root")
    elif not Path(config.nuplan_maps_root).exists():
        issues.append(f"nuplan_maps_root does not exist: {Path(config.nuplan_maps_root)}")
    if issues:
        return [], issues
    command = [
        str(_official_python(config)),
        str(entrypoint),
        f"train_test_split={config.train_test_split}",
        f"metric_cache_path={Path(config.metric_cache)}",
        f"worker={config.metric_cache_worker}",
        f"force_feature_computation={str(config.metric_cache_force_recompute).lower()}",
    ]
    if config.metric_cache_worker == "single_machine_thread_pool":
        command.append(f"worker.use_process_pool={str(config.metric_cache_use_process_pool).lower()}")
        if config.metric_cache_max_workers is not None:
            command.append(f"worker.max_workers={config.metric_cache_max_workers}")
    return command, []


def _runtime_dependencies(
    config: NavsimOfficialPreflightConfig,
    *,
    installed_modules: set[str] | None,
) -> dict[str, Any]:
    if installed_modules is not None:
        modules = {
            "hydra": "hydra" in installed_modules,
            "omegaconf": "omegaconf" in installed_modules,
            "nuplan": "nuplan" in installed_modules,
            "navsim": "navsim" in installed_modules or (Path(config.devkit_root) / "navsim").exists(),
            "navsim_package_path": (Path(config.devkit_root) / "navsim").exists(),
            "pytorch_lightning": "pytorch_lightning" in installed_modules,
        }
        probe_issues: list[str] = []
    elif config.eval_python is not None:
        modules, probe_issues = _probe_eval_python_dependencies(Path(config.eval_python), Path(config.devkit_root))
    else:
        modules = {
            "hydra": _module_installed("hydra", installed_modules),
            "omegaconf": _module_installed("omegaconf", installed_modules),
            "nuplan": _module_installed("nuplan", installed_modules),
            "navsim": False,
            "navsim_package_path": (Path(config.devkit_root) / "navsim").exists(),
            "pytorch_lightning": _module_installed("pytorch_lightning", installed_modules),
        }
        probe_issues = []

    issues = [*probe_issues]
    issues.extend(
        f"missing_python_module:{name}"
        for name in ("hydra", "omegaconf", "nuplan", "pytorch_lightning")
        if not modules.get(name)
    )
    if config.eval_python is not None and not modules.get("navsim"):
        issues.append("missing_python_module:navsim")
    if not modules["navsim_package_path"]:
        issues.append(f"missing_navsim_package_path:{Path(config.devkit_root) / 'navsim'}")
    return {
        "python_executable": str(_official_python(config)),
        "modules": modules,
        "issues": issues,
        "notes": (
            "Run NAVSIM official scripts with NAVSIM_EVAL_PYTHON or install the devkit so `navsim` is importable.",
            "`nuplan` is required before metric caching can import MetricCacheProcessor.",
            "`pytorch_lightning` is required before run_pdm_score.py can import NAVSIM AbstractAgent.",
        ),
    }


def _probe_eval_python_dependencies(eval_python: Path, devkit_root: Path) -> tuple[dict[str, bool], list[str]]:
    modules = {
        "hydra": False,
        "omegaconf": False,
        "nuplan": False,
        "navsim": False,
        "navsim_package_path": (devkit_root / "navsim").exists(),
        "pytorch_lightning": False,
    }
    if not eval_python.exists():
        return modules, [f"navsim_eval_python_not_found:{eval_python}"]
    script = (
        "import importlib.util, json, sys; "
        f"sys.path.insert(0, {str(devkit_root)!r}); "
        "mods={name: importlib.util.find_spec(name) is not None "
        "for name in ['hydra', 'omegaconf', 'nuplan', 'navsim', 'pytorch_lightning']}; "
        f"mods['navsim_package_path']={(devkit_root / 'navsim').exists()!r}; "
        "print(json.dumps(mods, sort_keys=True))"
    )
    completed = subprocess.run(
        [str(eval_python), "-c", script],
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return modules, [f"navsim_eval_python_probe_failed:{eval_python}"]
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        return modules, [f"navsim_eval_python_probe_invalid_json:{eval_python}"]
    return {str(key): bool(value) for key, value in payload.items()}, []


def _module_installed(name: str, installed_modules: set[str] | None) -> bool:
    if installed_modules is not None:
        return name in installed_modules
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight StarVLA's official NAVSIM metric gate.")
    parser.add_argument("--dataset-root", required=True, help="Extracted NAVSIM/OpenScene root.")
    parser.add_argument("--devkit-root", required=True, help="Official NAVSIM devkit checkout root.")
    parser.add_argument("--output-dir", required=True, help="NAVSIM official output directory.")
    parser.add_argument("--metric-cache", help="Official NAVSIM metric cache directory.")
    parser.add_argument("--nuplan-maps-root", help="nuPlan maps root required by NAVSIM metric caching.")
    parser.add_argument("--package-root", help="Optional package/archive root for audit context.")
    parser.add_argument("--exp-root", help="Optional NAVSIM experiment root.")
    parser.add_argument("--eval-python", help="Python executable for the NAVSIM official eval environment.")
    parser.add_argument("--agent-name", default="starvla_navsim_agent")
    parser.add_argument("--source-config", default="examples/NAVSIM/eval_files/starvla_navsim_agent.yaml")
    parser.add_argument("--train-test-split", default="navhard_two_stage")
    parser.add_argument("--experiment-name", default="starvla_navsim_eval")
    parser.add_argument("--starvla-agent-config", help="StarVLA train/eval YAML consumed by StarVLANAVSIMAgent.")
    parser.add_argument("--starvla-checkpoint", help="Optional StarVLA checkpoint path.")
    parser.add_argument("--starvla-device", default="cuda")
    parser.add_argument("--metric-cache-worker", default="single_machine_thread_pool")
    parser.add_argument("--metric-cache-max-workers", type=int)
    parser.add_argument("--metric-cache-thread-pool", action="store_true")
    parser.add_argument("--metric-cache-force-recompute", action="store_true")
    parser.add_argument("--install-agent-config", action="store_true")
    parser.add_argument("--overwrite-agent-config", action="store_true")
    parser.add_argument("--output", help="Optional JSON report path.")
    args = parser.parse_args(argv)

    report = build_navsim_official_preflight(
        NavsimOfficialPreflightConfig(
            dataset_root=args.dataset_root,
            devkit_root=args.devkit_root,
            output_dir=args.output_dir,
            metric_cache=args.metric_cache,
            nuplan_maps_root=args.nuplan_maps_root,
            package_root=args.package_root,
            exp_root=args.exp_root,
            eval_python=args.eval_python,
            agent_name=args.agent_name,
            source_config=args.source_config,
            train_test_split=args.train_test_split,
            experiment_name=args.experiment_name,
            starvla_agent_config=args.starvla_agent_config,
            starvla_checkpoint=args.starvla_checkpoint,
            starvla_device=args.starvla_device,
            metric_cache_worker=args.metric_cache_worker,
            metric_cache_use_process_pool=not args.metric_cache_thread_pool,
            metric_cache_max_workers=args.metric_cache_max_workers,
            metric_cache_force_recompute=args.metric_cache_force_recompute,
            install_agent_config=args.install_agent_config,
            overwrite_agent_config=args.overwrite_agent_config,
        )
    )
    if args.output:
        _write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
