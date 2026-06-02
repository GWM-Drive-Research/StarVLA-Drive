"""Preflight the isolated NAVSIM official evaluation Python environment."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

FORMAT_VERSION = "starvla_navsim_eval_env_preflight_v1"
REQUIRED_MODULES = ("hydra", "omegaconf", "nuplan")

CommandResolver = Callable[[str], str | None]
ModuleProbe = Callable[[str | Path, Sequence[str], Path], Mapping[str, bool]]
VersionProbe = Callable[[str | Path], str | None]


@dataclass(frozen=True)
class NavsimEvalEnvPreflightConfig:
    """Inputs for checking a NAVSIM official metric Python environment."""

    devkit_root: str | Path
    env_python: str | Path | None = None
    env_root: str | Path | None = None
    micromamba: str | Path | None = None
    python_version: str = "3.9"


def build_navsim_eval_env_preflight(
    config: NavsimEvalEnvPreflightConfig,
    *,
    command_resolver: CommandResolver = shutil.which,
    module_probe: ModuleProbe | None = None,
    version_probe: VersionProbe | None = None,
) -> dict[str, Any]:
    """Return a public-safe NAVSIM eval-environment preflight report."""

    devkit_root = Path(config.devkit_root)
    env_python = _resolve_env_python(config)
    env_root = _resolve_env_root(config, env_python)
    micromamba = _resolve_micromamba(config, command_resolver)
    tools = _available_tools(command_resolver, micromamba)
    devkit = _devkit_status(devkit_root)
    python_version = _probe_python_version(env_python, version_probe) if env_python is not None else None
    modules = _probe_modules(env_python, devkit_root, module_probe) if env_python is not None else {}
    issues = _issues(
        devkit=devkit,
        env_python=env_python,
        python_version=python_version,
        modules=modules,
        micromamba=micromamba,
        tools=tools,
        expected_python_version=config.python_version,
    )
    status = "ready" if not issues else "blocked"
    return {
        "format": FORMAT_VERSION,
        "benchmark": "navsim",
        "status": status,
        "issues": issues,
        "next_actions": _next_actions(issues),
        "devkit": devkit,
        "environment": {
            "env_root": str(env_root) if env_root is not None else None,
            "env_python": str(env_python) if env_python is not None else None,
            "python_version": python_version,
            "required_python_version": config.python_version,
            "micromamba": str(micromamba) if micromamba is not None else None,
            "modules": dict(modules),
        },
        "tools": tools,
        "commands": _commands(config, env_root=env_root, env_python=env_python, micromamba=micromamba),
        "claim_boundary": (
            "This only proves the NAVSIM official metric runtime is usable. PDMS/EPDMS still "
            "requires metric-cache metadata and a completed run_pdm_score artifact."
        ),
    }


def _resolve_env_python(config: NavsimEvalEnvPreflightConfig) -> Path | None:
    env_python = _optional_path(config.env_python)
    if env_python is not None:
        return env_python
    if config.env_root is not None:
        return Path(config.env_root) / "bin" / "python"
    return None


def _resolve_env_root(config: NavsimEvalEnvPreflightConfig, env_python: Path | None) -> Path | None:
    env_root = _optional_path(config.env_root)
    if env_root is not None:
        return env_root
    if env_python is not None and len(env_python.parts) >= 3 and env_python.parts[-2] == "bin":
        return env_python.parent.parent
    return None


def _resolve_micromamba(
    config: NavsimEvalEnvPreflightConfig,
    command_resolver: CommandResolver,
) -> Path | None:
    micromamba = _optional_path(config.micromamba)
    if micromamba is not None:
        return micromamba
    resolved = command_resolver("micromamba")
    return Path(resolved) if resolved else None


def _optional_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return Path(text)


def _available_tools(command_resolver: CommandResolver, micromamba: Path | None) -> dict[str, str | None]:
    return {
        "python3.9": command_resolver("python3.9"),
        "conda": command_resolver("conda"),
        "mamba": command_resolver("mamba"),
        "micromamba": str(micromamba) if micromamba is not None else None,
    }


def _devkit_status(devkit_root: Path) -> dict[str, Any]:
    requirements = devkit_root / "requirements.txt"
    environment = devkit_root / "environment.yml"
    setup = devkit_root / "setup.py"
    navsim_package = devkit_root / "navsim"
    return {
        "root": str(devkit_root),
        "exists": devkit_root.exists(),
        "requirements_txt": str(requirements),
        "requirements_txt_exists": requirements.exists(),
        "environment_yml": str(environment),
        "environment_yml_exists": environment.exists(),
        "setup_py": str(setup),
        "setup_py_exists": setup.exists(),
        "navsim_package_path": str(navsim_package),
        "navsim_package_path_exists": navsim_package.exists(),
    }


def _probe_python_version(env_python: Path, version_probe: VersionProbe | None) -> str | None:
    if not env_python.exists():
        return None
    if version_probe is not None:
        return version_probe(env_python)
    completed = subprocess.run(
        [str(env_python), "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _probe_modules(
    env_python: Path,
    devkit_root: Path,
    module_probe: ModuleProbe | None,
) -> Mapping[str, bool]:
    if not env_python.exists():
        return {}
    if module_probe is not None:
        return module_probe(env_python, REQUIRED_MODULES, devkit_root)
    script = (
        "import importlib.util, json, sys; "
        f"sys.path.insert(0, {str(devkit_root)!r}); "
        f"mods={{name: importlib.util.find_spec(name) is not None for name in {list(REQUIRED_MODULES)!r}}}; "
        "mods['navsim']=importlib.util.find_spec('navsim') is not None; "
        "print(json.dumps(mods, sort_keys=True))"
    )
    completed = subprocess.run([str(env_python), "-c", script], text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        return {}
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        return {}
    return {str(key): bool(value) for key, value in payload.items()}


def _issues(
    *,
    devkit: Mapping[str, Any],
    env_python: Path | None,
    python_version: str | None,
    modules: Mapping[str, bool],
    micromamba: Path | None,
    tools: Mapping[str, str | None],
    expected_python_version: str,
) -> list[str]:
    issues: list[str] = []
    if not devkit["exists"]:
        issues.append(f"missing_navsim_devkit_root:{devkit['root']}")
    for key in ("requirements_txt_exists", "setup_py_exists", "navsim_package_path_exists"):
        if not bool(devkit[key]):
            issues.append(f"missing_navsim_devkit_{key.removesuffix('_exists')}")
    if env_python is None:
        issues.append("missing_navsim_eval_python")
    elif not env_python.exists():
        issues.append(f"navsim_eval_python_not_found:{env_python}")
    elif python_version is None:
        issues.append("navsim_eval_python_probe_failed")
    if python_version is not None and not python_version.startswith(f"{expected_python_version}."):
        issues.append(f"navsim_eval_python_version_mismatch:{python_version}")
    if env_python is not None and env_python.exists() and python_version is not None and not modules:
        issues.append("navsim_eval_module_probe_failed")
    for module in REQUIRED_MODULES:
        if modules and not bool(modules.get(module)):
            issues.append(f"missing_python_module:{module}")
    if modules and not bool(modules.get("navsim")):
        issues.append("missing_python_module:navsim")
    if micromamba is not None and not micromamba.exists():
        issues.append(f"micromamba_not_found:{micromamba}")
    has_env_creator = (
        any(tools.get(name) for name in ("conda", "mamba"))
        or (micromamba is not None and micromamba.exists())
    )
    if env_python is None and not has_env_creator:
        issues.append("missing_env_creator")
    return issues


def _next_actions(issues: Sequence[str]) -> list[str]:
    actions: list[str] = []
    if any(issue.startswith("missing_navsim_devkit") for issue in issues):
        actions.append("point_navsim_devkit_root_at_official_checkout")
    if "missing_navsim_eval_python" in issues or any(issue.startswith("navsim_eval_python") for issue in issues):
        actions.append("create_navsim_python39_eval_env")
    has_missing_module = any(issue.startswith("missing_python_module:") for issue in issues)
    if has_missing_module or "navsim_eval_module_probe_failed" in issues:
        actions.append("install_navsim_requirements_into_eval_env")
    if "missing_env_creator" in issues or any(issue.startswith("micromamba_not_found:") for issue in issues):
        actions.append("provide_conda_mamba_or_micromamba_binary")
    if not actions:
        actions.append("run_navsim_official_preflight_with_eval_python")
    return actions


def _commands(
    config: NavsimEvalEnvPreflightConfig,
    *,
    env_root: Path | None,
    env_python: Path | None,
    micromamba: Path | None,
) -> dict[str, list[str]]:
    commands: dict[str, list[str]] = {}
    devkit = Path(config.devkit_root)
    if env_root is not None and micromamba is not None:
        commands["create_env"] = [
            str(micromamba),
            "create",
            "-y",
            "-p",
            str(env_root),
            "-c",
            "conda-forge",
            f"python={config.python_version}",
            "pip",
        ]
    if env_python is not None:
        commands["install_requirements"] = [
            str(env_python),
            "-m",
            "pip",
            "install",
            "-r",
            str(devkit / "requirements.txt"),
            "-e",
            str(devkit),
        ]
        commands["probe_modules"] = [
            str(env_python),
            "-c",
            "import hydra, omegaconf, nuplan, navsim; print('navsim_eval_env_ok')",
        ]
    return commands


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight the isolated NAVSIM official eval Python environment.")
    parser.add_argument("--devkit-root", required=True, help="Official NAVSIM devkit checkout root.")
    parser.add_argument("--env-python", help="Python executable for the NAVSIM official eval environment.")
    parser.add_argument("--env-root", help="Target prefix for an isolated NAVSIM eval environment.")
    parser.add_argument("--micromamba", help="Optional micromamba binary path.")
    parser.add_argument("--python-version", default="3.9")
    parser.add_argument("--output", help="Optional JSON report path.")
    args = parser.parse_args(argv)

    report = build_navsim_eval_env_preflight(
        NavsimEvalEnvPreflightConfig(
            devkit_root=args.devkit_root,
            env_python=args.env_python,
            env_root=args.env_root,
            micromamba=args.micromamba,
            python_version=args.python_version,
        )
    )
    if args.output:
        _write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
