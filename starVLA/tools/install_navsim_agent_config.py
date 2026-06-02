"""Install the StarVLA NAVSIM agent config into an official NAVSIM devkit tree."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

NAVSIM_AGENT_CONFIG_RELATIVE_DIR = "navsim/planning/script/config/common/agent"


def install_navsim_agent_config(
    *,
    devkit_root: str | Path,
    source_config: str | Path = "examples/NAVSIM/eval_files/starvla_navsim_agent.yaml",
    agent_name: str = "starvla_navsim_agent",
    overwrite: bool = False,
) -> Path:
    source_path = Path(source_config)
    if not source_path.exists():
        raise FileNotFoundError(f"StarVLA NAVSIM agent config not found: {source_path}")
    if not agent_name.strip():
        raise ValueError("agent_name must be a non-empty string")

    destination = Path(devkit_root) / NAVSIM_AGENT_CONFIG_RELATIVE_DIR / f"{agent_name}.yaml"
    if destination.exists() and not overwrite:
        raise FileExistsError(f"NAVSIM agent config already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install StarVLA's NAVSIM official-agent Hydra config.")
    parser.add_argument("--devkit-root", required=True, help="NAVSIM devkit root.")
    parser.add_argument(
        "--source-config",
        default="examples/NAVSIM/eval_files/starvla_navsim_agent.yaml",
        help="Source StarVLA NAVSIM agent YAML.",
    )
    parser.add_argument("--agent-name", default="starvla_navsim_agent", help="Installed Hydra agent config name.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing NAVSIM agent config.")
    args = parser.parse_args(argv)

    destination = install_navsim_agent_config(
        devkit_root=args.devkit_root,
        source_config=args.source_config,
        agent_name=args.agent_name,
        overwrite=args.overwrite,
    )
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
