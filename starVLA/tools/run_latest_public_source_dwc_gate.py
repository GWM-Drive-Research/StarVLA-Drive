"""Run the strict DWC gate for the latest public VLA/WMA source expansion.

This tool is intentionally a thin orchestrator over ``run_trainability_smoke``.
It selects the newest public-source framework rows, resolves their real DWC
manifests, and keeps public-fixture smoke separate from real/private-scratch
evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# Keep the smoke gate usable on local macOS wheels that may load duplicate
# OpenMP runtimes through torch/numpy.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from starVLA.latest_public_source_gate_plan import LATEST_PUBLIC_SOURCE_FRAMEWORKS
from starVLA.tools.run_trainability_smoke import (
    DEFAULT_BENCH2DRIVE_MANIFEST,
    DEFAULT_KITTI360_MANIFEST,
    DEFAULT_NAVSIM_MANIFEST,
    DEFAULT_NUPLAN_MANIFEST,
    DEFAULT_NUSCENES_MANIFEST,
    TrainabilitySmokeCase,
    run_trainability_smoke,
)

FORMAT_VERSION = "starvla_latest_public_source_dwc_gate_v1"
REQUIRED_TRAINABILITY_SCOPE = "real_or_private_scratch"
PUBLIC_FIXTURE_SCOPE = "public_fixture"


@dataclass(frozen=True)
class LatestPublicSourceGateSpec:
    """A real-data gate slice for newly added public VLA/WMA algorithms."""

    case_id: str
    dataset: str
    frameworks: tuple[str, ...]
    default_manifest: str
    manifest_env: str
    root_envs: tuple[str, ...]

    @property
    def default_root(self) -> str:
        return str(Path(self.default_manifest).parent)


LATEST_PUBLIC_SOURCE_GATE_SPECS = (
    LatestPublicSourceGateSpec(
        case_id="navsim_fixture",
        dataset="NAVSIM/OpenScene",
        frameworks=(
            "UniWorldVLACompat",
            "OneDriveCompat",
            "AutoDriveP3Compat",
            "DynFlowDriveCompat",
            "MeanFuserCompat",
            "CoWVLACompat",
            "SimScalePlanner",
            "DVGT2Compat",
            "LightVLACompat",
        ),
        default_manifest=DEFAULT_NAVSIM_MANIFEST,
        manifest_env="STARVLA_DWC_NAVSIM_MANIFEST",
        root_envs=("STARVLA_DWC_NAVSIM_ROOT", "STARVLA_DWC_NAVSIM_WINDOW_ROOT"),
    ),
    LatestPublicSourceGateSpec(
        case_id="nuscenes_fixture",
        dataset="nuScenes mini",
        frameworks=(
            "SennaCompat",
            "DrivePICompat",
            "GenieDriveCompat",
            "GenesisWorldModelCompat",
            "DGGTCompat",
            "GSDriveCompat",
            "MindDriverCompat",
            "DoScenesVLMPlanningCompat",
            "HermesV2Compat",
            "RAD2Compat",
            "DriveJEPAPlanner",
        ),
        default_manifest=DEFAULT_NUSCENES_MANIFEST,
        manifest_env="STARVLA_DWC_NUSCENES_MANIFEST",
        root_envs=("STARVLA_DWC_NUSCENES_ROOT", "STARVLA_DWC_NUSCENES_WINDOW_ROOT"),
    ),
    LatestPublicSourceGateSpec(
        case_id="bench2drive_fixture",
        dataset="Bench2Drive",
        frameworks=("SimLingoCompat", "OrionCompat", "WiseADCompat", "DeepSightCompat", "DriveMyWayCompat"),
        default_manifest=DEFAULT_BENCH2DRIVE_MANIFEST,
        manifest_env="STARVLA_DWC_BENCH2DRIVE_MANIFEST",
        root_envs=("STARVLA_DWC_BENCH2DRIVE_ROOT", "STARVLA_DWC_BENCH2DRIVE_WINDOW_ROOT"),
    ),
    LatestPublicSourceGateSpec(
        case_id="nuplan_fixture",
        dataset="nuPlan",
        frameworks=("StateTransformerPlanner",),
        default_manifest=DEFAULT_NUPLAN_MANIFEST,
        manifest_env="STARVLA_DWC_NUPLAN_MANIFEST",
        root_envs=("STARVLA_DWC_NUPLAN_ROOT", "STARVLA_DWC_NUPLAN_WINDOW_ROOT"),
    ),
    LatestPublicSourceGateSpec(
        case_id="kitti360_fixture",
        dataset="KITTI-360",
        frameworks=("R3DPACompat",),
        default_manifest=DEFAULT_KITTI360_MANIFEST,
        manifest_env="STARVLA_DWC_KITTI360_MANIFEST",
        root_envs=("STARVLA_DWC_KITTI360_ROOT", "STARVLA_DWC_KITTI360_WINDOW_ROOT"),
    ),
)


def build_latest_public_source_case_plan(
    *,
    navsim_manifest: str | Path | None = None,
    navsim_root: str | Path | None = None,
    nuscenes_manifest: str | Path | None = None,
    nuscenes_root: str | Path | None = None,
    bench2drive_manifest: str | Path | None = None,
    bench2drive_root: str | Path | None = None,
    nuplan_manifest: str | Path | None = None,
    nuplan_root: str | Path | None = None,
    kitti360_manifest: str | Path | None = None,
    kitti360_root: str | Path | None = None,
    allow_public_fixtures: bool = False,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Resolve the latest-source gate plan from args, env vars, or public fixtures."""

    env = os.environ if environ is None else environ
    manifest_args = {
        "navsim_fixture": navsim_manifest,
        "nuscenes_fixture": nuscenes_manifest,
        "bench2drive_fixture": bench2drive_manifest,
        "nuplan_fixture": nuplan_manifest,
        "kitti360_fixture": kitti360_manifest,
    }
    root_args = {
        "navsim_fixture": navsim_root,
        "nuscenes_fixture": nuscenes_root,
        "bench2drive_fixture": bench2drive_root,
        "nuplan_fixture": nuplan_root,
        "kitti360_fixture": kitti360_root,
    }
    rows: list[dict[str, Any]] = []
    for spec in LATEST_PUBLIC_SOURCE_GATE_SPECS:
        manifest_path, manifest_source = _resolve_path(
            explicit=manifest_args[spec.case_id],
            env_keys=(spec.manifest_env,),
            default=spec.default_manifest,
            allow_public_fixtures=allow_public_fixtures,
            environ=env,
            case_id=spec.case_id,
            value_name="manifest",
        )
        window_root, window_root_source = _resolve_path(
            explicit=root_args[spec.case_id],
            env_keys=spec.root_envs,
            default=spec.default_root,
            allow_public_fixtures=allow_public_fixtures,
            environ=env,
            case_id=spec.case_id,
            value_name="window_root",
        )
        rows.append(
            {
                "case_id": spec.case_id,
                "dataset": spec.dataset,
                "manifest_path": str(manifest_path),
                "manifest_source": manifest_source,
                "window_root": str(window_root),
                "window_root_source": window_root_source,
                "frameworks": list(spec.frameworks),
            }
        )
    return tuple(rows)


def build_latest_public_source_cases(
    *,
    navsim_manifest: str | Path | None = None,
    navsim_root: str | Path | None = None,
    nuscenes_manifest: str | Path | None = None,
    nuscenes_root: str | Path | None = None,
    bench2drive_manifest: str | Path | None = None,
    bench2drive_root: str | Path | None = None,
    nuplan_manifest: str | Path | None = None,
    nuplan_root: str | Path | None = None,
    kitti360_manifest: str | Path | None = None,
    kitti360_root: str | Path | None = None,
    allow_public_fixtures: bool = False,
    environ: Mapping[str, str] | None = None,
) -> tuple[TrainabilitySmokeCase, ...]:
    """Return trainability cases for the latest public-source expansion gate."""

    plan = build_latest_public_source_case_plan(
        navsim_manifest=navsim_manifest,
        navsim_root=navsim_root,
        nuscenes_manifest=nuscenes_manifest,
        nuscenes_root=nuscenes_root,
        bench2drive_manifest=bench2drive_manifest,
        bench2drive_root=bench2drive_root,
        nuplan_manifest=nuplan_manifest,
        nuplan_root=nuplan_root,
        kitti360_manifest=kitti360_manifest,
        kitti360_root=kitti360_root,
        allow_public_fixtures=allow_public_fixtures,
        environ=environ,
    )
    return tuple(
        TrainabilitySmokeCase(
            case_id=str(row["case_id"]),
            dataset=str(row["dataset"]),
            manifest_path=str(row["manifest_path"]),
            window_root=str(row["window_root"]),
            frameworks=tuple(str(framework) for framework in row["frameworks"]),
        )
        for row in plan
    )


def run_latest_public_source_dwc_gate(
    *,
    case_plan: Sequence[Mapping[str, Any]],
    cases: Sequence[TrainabilitySmokeCase],
    devices: Sequence[str],
    allow_public_fixtures: bool = False,
    smoke_runner: Any = run_trainability_smoke,
    learning_rate: float = 1e-4,
    image_size: tuple[int, int] = (8, 8),
    context_dim: int = 16,
    num_diffusion_steps: int = 4,
) -> dict[str, Any]:
    """Run the latest public-source gate and return a structured artifact."""

    execution_scope = _execution_scope(case_plan)
    trainability_artifact = smoke_runner(
        cases,
        devices=devices,
        learning_rate=learning_rate,
        image_size=image_size,
        context_dim=context_dim,
        num_diffusion_steps=num_diffusion_steps,
    )
    scope_errors = _scope_errors(
        trainability_artifact["rows"],
        enforce=execution_scope != PUBLIC_FIXTURE_SCOPE,
    )
    status = "fail" if scope_errors else trainability_artifact["status"]
    return {
        "format": FORMAT_VERSION,
        "status": status,
        "execution_scope": execution_scope,
        "required_trainability_scope": REQUIRED_TRAINABILITY_SCOPE,
        "public_fixture_allowed": allow_public_fixtures,
        "frameworks": list(LATEST_PUBLIC_SOURCE_FRAMEWORKS),
        "case_plan": [dict(row) for row in case_plan],
        "trainability_artifact": trainability_artifact,
        "scope_validation": {
            "required": REQUIRED_TRAINABILITY_SCOPE,
            "enforced": execution_scope != PUBLIC_FIXTURE_SCOPE,
            "errors": scope_errors,
        },
        "summary": {
            "cases": len(cases),
            "frameworks": len(LATEST_PUBLIC_SOURCE_FRAMEWORKS),
            "trainability_rows": trainability_artifact["summary"]["framework_device_rows"],
            "passed": trainability_artifact["summary"]["passed"],
            "failed": trainability_artifact["summary"]["failed"] + len(scope_errors),
        },
        "claim_boundary": [
            "This gate proves StarVLA wiring, finite loss, backward pass, and parameter update only.",
            "Public fixture execution is local smoke evidence, not DWC real-data trainability.",
            "DWC trainability is not an official NAVSIM, Waymo RFS, or Bench2Drive SOTA metric.",
            (
                "Faithful reproduction still requires upstream recipe, checkpoint/config mapping, "
                "license note, and metric audit."
            ),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the latest public-source DWC trainability gate.")
    parser.add_argument("--output", required=True, help="Output JSON artifact path.")
    parser.add_argument("--device", action="append", default=None, help="cpu, cuda, cuda_if_available, or auto.")
    parser.add_argument("--allow-public-fixtures", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--context-dim", type=int, default=16)
    parser.add_argument("--num-diffusion-steps", type=int, default=4)
    parser.add_argument("--image-size", type=int, nargs=2, default=(8, 8), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--navsim-manifest")
    parser.add_argument("--navsim-root")
    parser.add_argument("--nuscenes-manifest")
    parser.add_argument("--nuscenes-root")
    parser.add_argument("--bench2drive-manifest")
    parser.add_argument("--bench2drive-root")
    parser.add_argument("--nuplan-manifest")
    parser.add_argument("--nuplan-root")
    parser.add_argument("--kitti360-manifest")
    parser.add_argument("--kitti360-root")
    args = parser.parse_args(argv)

    try:
        case_plan = build_latest_public_source_case_plan(
            navsim_manifest=args.navsim_manifest,
            navsim_root=args.navsim_root,
            nuscenes_manifest=args.nuscenes_manifest,
            nuscenes_root=args.nuscenes_root,
            bench2drive_manifest=args.bench2drive_manifest,
            bench2drive_root=args.bench2drive_root,
            nuplan_manifest=args.nuplan_manifest,
            nuplan_root=args.nuplan_root,
            kitti360_manifest=args.kitti360_manifest,
            kitti360_root=args.kitti360_root,
            allow_public_fixtures=args.allow_public_fixtures,
        )
        cases = build_latest_public_source_cases(
            navsim_manifest=args.navsim_manifest,
            navsim_root=args.navsim_root,
            nuscenes_manifest=args.nuscenes_manifest,
            nuscenes_root=args.nuscenes_root,
            bench2drive_manifest=args.bench2drive_manifest,
            bench2drive_root=args.bench2drive_root,
            nuplan_manifest=args.nuplan_manifest,
            nuplan_root=args.nuplan_root,
            kitti360_manifest=args.kitti360_manifest,
            kitti360_root=args.kitti360_root,
            allow_public_fixtures=args.allow_public_fixtures,
        )
        payload = run_latest_public_source_dwc_gate(
            case_plan=case_plan,
            cases=cases,
            devices=args.device or ["auto"],
            allow_public_fixtures=args.allow_public_fixtures,
            learning_rate=args.learning_rate,
            image_size=tuple(args.image_size),
            context_dim=args.context_dim,
            num_diffusion_steps=args.num_diffusion_steps,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc), "status": "error"}, sort_keys=True), file=sys.stderr)
        return 2

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "rows": payload["summary"]["trainability_rows"],
                "status": payload["status"],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["status"] == "pass" else 1


def _resolve_path(
    *,
    explicit: str | Path | None,
    env_keys: Sequence[str],
    default: str,
    allow_public_fixtures: bool,
    environ: Mapping[str, str],
    case_id: str,
    value_name: str,
) -> tuple[str, str]:
    if explicit is not None:
        path = str(explicit)
        source = "arg"
    else:
        path = ""
        source = ""
        for env_key in env_keys:
            value = environ.get(env_key)
            if value:
                path = value
                source = f"env:{env_key}"
                break
        if not path:
            if not allow_public_fixtures:
                env_hint = " or ".join(env_keys)
                raise ValueError(
                    f"{case_id} {value_name} requires an explicit path or env var ({env_hint}); "
                    "public fixtures require --allow-public-fixtures"
                )
            path = default
            source = "default_public_fixture"
    if _is_public_fixture_path(path) and not allow_public_fixtures:
        raise ValueError(
            f"{case_id} {value_name} points at a public fixture ({path}); "
            "pass a DWC/private-scratch path or add --allow-public-fixtures for local smoke only"
        )
    return path, source


def _execution_scope(case_plan: Sequence[Mapping[str, Any]]) -> str:
    for row in case_plan:
        if _is_public_fixture_path(str(row["manifest_path"])) or _is_public_fixture_path(str(row["window_root"])):
            return PUBLIC_FIXTURE_SCOPE
    return REQUIRED_TRAINABILITY_SCOPE


def _scope_errors(rows: Sequence[Mapping[str, Any]], *, enforce: bool) -> list[dict[str, str]]:
    if not enforce:
        return []
    errors: list[dict[str, str]] = []
    for row in rows:
        manifest_path = str(row.get("manifest_path", ""))
        scope = PUBLIC_FIXTURE_SCOPE if _is_public_fixture_path(manifest_path) else REQUIRED_TRAINABILITY_SCOPE
        if scope != REQUIRED_TRAINABILITY_SCOPE:
            errors.append(
                {
                    "case_id": str(row.get("case_id", "")),
                    "framework": str(row.get("framework", "")),
                    "actual": scope,
                    "expected": REQUIRED_TRAINABILITY_SCOPE,
                }
            )
    return errors


def _is_public_fixture_path(path: str) -> bool:
    path_text = path.replace("\\", "/")
    if path_text.startswith("examples/") or "/examples/" in path_text:
        return True
    repo_root = Path(__file__).resolve().parents[2]
    examples_root = (repo_root / "examples").resolve()
    resolved = Path(path).expanduser().resolve(strict=False)
    return resolved == examples_root or examples_root in resolved.parents


if __name__ == "__main__":
    raise SystemExit(main())
