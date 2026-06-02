"""Run canonical-manifest trainability smokes for driving algorithm families.

The smoke performs one real optimization step per selected dataset/framework
pair. It is intentionally small enough for public fixtures and DWC scratch
manifests, while still proving dataloader -> framework -> loss -> backward ->
parameter update wiring.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from starVLA.canonical import read_manifest
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework

DEFAULT_NAVSIM_MANIFEST = "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_NUSCENES_MANIFEST = "examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_WAYMO_E2E_MANIFEST = "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_BENCH2DRIVE_MANIFEST = "examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_ARGOVERSE2_MANIFEST = "examples/Argoverse2/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_NUPLAN_MANIFEST = "examples/nuPlan/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_KITTI360_MANIFEST = "examples/KITTI360/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_PANDASET_MANIFEST = "examples/PandaSet/fixtures/manifest_smoke/manifest.jsonl"
DEFAULT_ARGOVERSE2_PRETRAINING_MANIFEST = "examples/Argoverse2/fixtures/pretraining_smoke/manifest.jsonl"
DEFAULT_KITTI360_PRETRAINING_MANIFEST = "examples/KITTI360/fixtures/pretraining_smoke/manifest.jsonl"


@dataclass(frozen=True)
class TrainabilitySmokeCase:
    """One dataset manifest plus the framework entries expected to train on it."""

    case_id: str
    dataset: str
    manifest_path: str
    window_root: str
    frameworks: tuple[str, ...]
    image_root: str | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if not self.dataset.strip():
            raise ValueError("dataset must be non-empty")
        if not self.frameworks:
            raise ValueError(f"{self.case_id} must include at least one framework")
        object.__setattr__(self, "frameworks", tuple(self.frameworks))

    def with_frameworks(self, frameworks: Sequence[str]) -> "TrainabilitySmokeCase":
        return replace(self, frameworks=tuple(frameworks))

    def with_paths(
        self,
        *,
        manifest_path: str | Path | None = None,
        window_root: str | Path | None = None,
        image_root: str | Path | None = None,
    ) -> "TrainabilitySmokeCase":
        return replace(
            self,
            manifest_path=str(manifest_path) if manifest_path is not None else self.manifest_path,
            window_root=str(window_root) if window_root is not None else self.window_root,
            image_root=str(image_root) if image_root is not None else self.image_root,
        )


def default_trainability_cases(
    *,
    navsim_manifest: str | Path = DEFAULT_NAVSIM_MANIFEST,
    nuscenes_manifest: str | Path = DEFAULT_NUSCENES_MANIFEST,
    waymo_e2e_manifest: str | Path = DEFAULT_WAYMO_E2E_MANIFEST,
    bench2drive_manifest: str | Path = DEFAULT_BENCH2DRIVE_MANIFEST,
    navsim_root: str | Path | None = None,
    nuscenes_root: str | Path | None = None,
    waymo_e2e_root: str | Path | None = None,
    bench2drive_root: str | Path | None = None,
) -> tuple[TrainabilitySmokeCase, ...]:
    """Return the standard public P0/P1 trainability matrix."""

    return (
        TrainabilitySmokeCase(
            case_id="navsim_fixture",
            dataset="NAVSIM/OpenScene",
            manifest_path=str(navsim_manifest),
            window_root=str(navsim_root or Path(navsim_manifest).parent),
            frameworks=(
                "DrivingPDMPlanner",
                "DrivingTransFuserPlanner",
                "OneVLCompat",
                "ReCogDriveCompat",
                "LaSTVLACompat",
                "DriveVLAW0Compat",
                "VGGDriveCompat",
                "UniWorldVLACompat",
                "AlpamayoReasoningCompat",
                "ReasoningVLACompat",
                "WAMFlowPlanner",
                "WAMDiffPlanner",
                "ReflectDriveCompat",
                "DriveLaWCompat",
                "ExploreVLACompat",
                "VectorWorldCompat",
                "SNGVLACompat",
                "ELFVLACompat",
                "OneDriveCompat",
                "AutoDriveP3Compat",
                "DynFlowDriveCompat",
                "MeanFuserCompat",
                "CoWVLACompat",
                "SimScalePlanner",
                "DVGT2Compat",
                "LightVLACompat",
            ),
        ),
        TrainabilitySmokeCase(
            case_id="nuscenes_fixture",
            dataset="nuScenes mini",
            manifest_path=str(nuscenes_manifest),
            window_root=str(nuscenes_root or Path(nuscenes_manifest).parent),
            frameworks=(
                "QwenDrivingTrajectory",
                "OpenDriveVLACompat",
                "AutoVLACompat",
                "AutoDriveR2Compat",
                "EvoDriveVLACompat",
                "FSDriveCompat",
                "KnowValCompat",
                "SennaCompat",
                "ImpromptuVLACompat",
                "ChainFlowVLACompat",
                "DriveWorldVLACompat",
                "SAMoEVLACompat",
                "LatentVLACompat",
                "ColaVLACompat",
                "OpenREADCompat",
                "AlphaDriveCompat",
                "WorldSplatCompat",
                "GenesisWorldModelCompat",
                "DGGTCompat",
                "DrivePICompat",
                "GenieDriveCompat",
                "World4DriveCompat",
                "DriveJEPAPlanner",
                "SparseOccVLACompat",
                "ResWorldCompat",
                "WorldDriveCompat",
                "LiDriveVLMCompat",
                "LiGaussianADCompat",
                "GSDriveCompat",
                "MindDriverCompat",
                "DoScenesVLMPlanningCompat",
                "HermesV2Compat",
                "RAD2Compat",
            ),
        ),
        TrainabilitySmokeCase(
            case_id="waymo_e2e_fixture",
            dataset="Waymo E2E/WOD-E2E",
            manifest_path=str(waymo_e2e_manifest),
            window_root=str(waymo_e2e_root or Path(waymo_e2e_manifest).parent),
            frameworks=(
                "DiffusionLTFPlanner",
                "CoWorldVLACompat",
                "MindVLAU1Compat",
                "AutoMoTCompat",
                "LiReconDreamerCompat",
                "LiDriveDreamer4DCompat",
                "LiGeoDriveCompat",
            ),
        ),
        TrainabilitySmokeCase(
            case_id="bench2drive_fixture",
            dataset="Bench2Drive",
            manifest_path=str(bench2drive_manifest),
            window_root=str(bench2drive_root or Path(bench2drive_manifest).parent),
            frameworks=(
                "UniDriveVLACompat",
                "SimLingoCompat",
                "MindDriveCompat",
                "OrionCompat",
                "WiseADCompat",
                "VLAWorldCompat",
                "LVDriveCompat",
                "StyleVLACompat",
                "DriveMoECompat",
                "CoReVLACompat",
                "VECTORDriveCompat",
                "DeepSightCompat",
                "DriveMyWayCompat",
            ),
        ),
    )


def p2_trainability_cases(
    *,
    argoverse2_manifest: str | Path = DEFAULT_ARGOVERSE2_MANIFEST,
    nuplan_manifest: str | Path = DEFAULT_NUPLAN_MANIFEST,
    kitti360_manifest: str | Path = DEFAULT_KITTI360_MANIFEST,
    pandaset_manifest: str | Path = DEFAULT_PANDASET_MANIFEST,
    argoverse2_root: str | Path | None = None,
    nuplan_root: str | Path | None = None,
    kitti360_root: str | Path | None = None,
    pandaset_root: str | Path | None = None,
) -> tuple[TrainabilitySmokeCase, ...]:
    """Return the standard public P2 dataset-trainability matrix."""

    p2_frameworks = ("DrivingTrajectorySmoke", "DriveWorldVLACompat")
    return (
        TrainabilitySmokeCase(
            case_id="argoverse2_fixture",
            dataset="Argoverse 2",
            manifest_path=str(argoverse2_manifest),
            window_root=str(argoverse2_root or Path(argoverse2_manifest).parent),
            frameworks=p2_frameworks,
        ),
        TrainabilitySmokeCase(
            case_id="nuplan_fixture",
            dataset="nuPlan",
            manifest_path=str(nuplan_manifest),
            window_root=str(nuplan_root or Path(nuplan_manifest).parent),
            frameworks=(*p2_frameworks, "DriveMRPCompat", "StateTransformerPlanner"),
        ),
        TrainabilitySmokeCase(
            case_id="kitti360_fixture",
            dataset="KITTI-360",
            manifest_path=str(kitti360_manifest),
            window_root=str(kitti360_root or Path(kitti360_manifest).parent),
            frameworks=(*p2_frameworks, "R3DPACompat"),
        ),
        TrainabilitySmokeCase(
            case_id="pandaset_fixture",
            dataset="PandaSet",
            manifest_path=str(pandaset_manifest),
            window_root=str(pandaset_root or Path(pandaset_manifest).parent),
            frameworks=p2_frameworks,
        ),
    )


def p2_pretraining_cases(
    *,
    argoverse2_pretraining_manifest: str | Path = DEFAULT_ARGOVERSE2_PRETRAINING_MANIFEST,
    kitti360_pretraining_manifest: str | Path = DEFAULT_KITTI360_PRETRAINING_MANIFEST,
    argoverse2_pretraining_root: str | Path | None = None,
    kitti360_pretraining_root: str | Path | None = None,
) -> tuple[TrainabilitySmokeCase, ...]:
    """Return pretraining-only P2 cases that are not trajectory-action gates."""

    return (
        TrainabilitySmokeCase(
            case_id="argoverse2_pretraining",
            dataset="Argoverse 2 pretraining-only",
            manifest_path=str(argoverse2_pretraining_manifest),
            window_root=str(argoverse2_pretraining_root or Path(argoverse2_pretraining_manifest).parent),
            frameworks=("DrivingPretrainingSmoke",),
        ),
        TrainabilitySmokeCase(
            case_id="kitti360_pretraining",
            dataset="KITTI-360 pretraining-only",
            manifest_path=str(kitti360_pretraining_manifest),
            window_root=str(kitti360_pretraining_root or Path(kitti360_pretraining_manifest).parent),
            frameworks=("DrivingPretrainingSmoke",),
        ),
    )


def all_public_trainability_cases(
    *,
    navsim_manifest: str | Path = DEFAULT_NAVSIM_MANIFEST,
    nuscenes_manifest: str | Path = DEFAULT_NUSCENES_MANIFEST,
    waymo_e2e_manifest: str | Path = DEFAULT_WAYMO_E2E_MANIFEST,
    bench2drive_manifest: str | Path = DEFAULT_BENCH2DRIVE_MANIFEST,
    argoverse2_manifest: str | Path = DEFAULT_ARGOVERSE2_MANIFEST,
    nuplan_manifest: str | Path = DEFAULT_NUPLAN_MANIFEST,
    kitti360_manifest: str | Path = DEFAULT_KITTI360_MANIFEST,
    pandaset_manifest: str | Path = DEFAULT_PANDASET_MANIFEST,
    navsim_root: str | Path | None = None,
    nuscenes_root: str | Path | None = None,
    waymo_e2e_root: str | Path | None = None,
    bench2drive_root: str | Path | None = None,
    argoverse2_root: str | Path | None = None,
    nuplan_root: str | Path | None = None,
    kitti360_root: str | Path | None = None,
    pandaset_root: str | Path | None = None,
) -> tuple[TrainabilitySmokeCase, ...]:
    """Return every public non-private autonomous-driving trainability case."""

    return (
        *default_trainability_cases(
            navsim_manifest=navsim_manifest,
            navsim_root=navsim_root,
            nuscenes_manifest=nuscenes_manifest,
            nuscenes_root=nuscenes_root,
            waymo_e2e_manifest=waymo_e2e_manifest,
            waymo_e2e_root=waymo_e2e_root,
            bench2drive_manifest=bench2drive_manifest,
            bench2drive_root=bench2drive_root,
        ),
        *p2_trainability_cases(
            argoverse2_manifest=argoverse2_manifest,
            argoverse2_root=argoverse2_root,
            nuplan_manifest=nuplan_manifest,
            nuplan_root=nuplan_root,
            kitti360_manifest=kitti360_manifest,
            kitti360_root=kitti360_root,
            pandaset_manifest=pandaset_manifest,
            pandaset_root=pandaset_root,
        ),
    )


def run_trainability_smoke(
    cases: Sequence[TrainabilitySmokeCase],
    *,
    devices: Sequence[str] = ("cpu",),
    learning_rate: float = 1e-4,
    image_size: tuple[int, int] = (8, 8),
    context_dim: int = 16,
    num_diffusion_steps: int = 4,
) -> dict[str, Any]:
    """Run one optimization step for every selected case/framework/device."""

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    resolved_devices = _resolve_devices(devices)
    rows: list[dict[str, Any]] = []
    for case in cases:
        _validate_case_paths(case)
        record_count = len(read_manifest(case.manifest_path))
        for framework in case.frameworks:
            for device in resolved_devices:
                rows.append(
                    _run_one_step(
                        case,
                        framework,
                        device=device,
                        learning_rate=learning_rate,
                        image_size=image_size,
                        context_dim=context_dim,
                        num_diffusion_steps=num_diffusion_steps,
                        record_count=record_count,
                    )
                )
    status = "pass" if rows and all(row["status"] == "pass" for row in rows) else "fail"
    return {
        "format": "starvla_trainability_smoke_v1",
        "status": status,
        "devices": list(resolved_devices),
        "rows": rows,
        "summary": {
            "cases": len(cases),
            "framework_device_rows": len(rows),
            "passed": sum(1 for row in rows if row["status"] == "pass"),
            "failed": sum(1 for row in rows if row["status"] != "pass"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run StarVLA driving trainability smoke gates.")
    parser.add_argument("--output", required=True, help="Output JSON artifact path.")
    parser.add_argument("--case", action="append", default=[], help="Case id to include. Repeatable.")
    parser.add_argument("--framework", action="append", default=[], help="Framework name to include. Repeatable.")
    parser.add_argument("--device", action="append", default=None, help="cpu, cuda, cuda_if_available, or auto.")
    parser.add_argument("--include-p2", action="store_true", help="Include public P2 dataset fixture cases.")
    parser.add_argument(
        "--include-p2-pretraining",
        action="store_true",
        help="Include pretraining-only P2 candidates. These do not count as trajectory-action gates.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--context-dim", type=int, default=16)
    parser.add_argument("--num-diffusion-steps", type=int, default=4)
    parser.add_argument("--image-size", type=int, nargs=2, default=(8, 8), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--navsim-manifest", default=DEFAULT_NAVSIM_MANIFEST)
    parser.add_argument("--navsim-root")
    parser.add_argument("--nuscenes-manifest", default=DEFAULT_NUSCENES_MANIFEST)
    parser.add_argument("--nuscenes-root")
    parser.add_argument("--waymo-e2e-manifest", default=DEFAULT_WAYMO_E2E_MANIFEST)
    parser.add_argument("--waymo-e2e-root")
    parser.add_argument("--bench2drive-manifest", default=DEFAULT_BENCH2DRIVE_MANIFEST)
    parser.add_argument("--bench2drive-root")
    parser.add_argument("--argoverse2-manifest", default=DEFAULT_ARGOVERSE2_MANIFEST)
    parser.add_argument("--argoverse2-root")
    parser.add_argument("--nuplan-manifest", default=DEFAULT_NUPLAN_MANIFEST)
    parser.add_argument("--nuplan-root")
    parser.add_argument("--kitti360-manifest", default=DEFAULT_KITTI360_MANIFEST)
    parser.add_argument("--kitti360-root")
    parser.add_argument("--pandaset-manifest", default=DEFAULT_PANDASET_MANIFEST)
    parser.add_argument("--pandaset-root")
    parser.add_argument("--argoverse2-pretraining-manifest", default=DEFAULT_ARGOVERSE2_PRETRAINING_MANIFEST)
    parser.add_argument("--argoverse2-pretraining-root")
    parser.add_argument("--kitti360-pretraining-manifest", default=DEFAULT_KITTI360_PRETRAINING_MANIFEST)
    parser.add_argument("--kitti360-pretraining-root")
    args = parser.parse_args(argv)

    case_kwargs = {
        "navsim_manifest": args.navsim_manifest,
        "navsim_root": args.navsim_root,
        "nuscenes_manifest": args.nuscenes_manifest,
        "nuscenes_root": args.nuscenes_root,
        "waymo_e2e_manifest": args.waymo_e2e_manifest,
        "waymo_e2e_root": args.waymo_e2e_root,
        "bench2drive_manifest": args.bench2drive_manifest,
        "bench2drive_root": args.bench2drive_root,
    }
    cases = (
        all_public_trainability_cases(
            **case_kwargs,
            argoverse2_manifest=args.argoverse2_manifest,
            argoverse2_root=args.argoverse2_root,
            nuplan_manifest=args.nuplan_manifest,
            nuplan_root=args.nuplan_root,
            kitti360_manifest=args.kitti360_manifest,
            kitti360_root=args.kitti360_root,
            pandaset_manifest=args.pandaset_manifest,
            pandaset_root=args.pandaset_root,
        )
        if args.include_p2
        else default_trainability_cases(**case_kwargs)
    )
    if args.include_p2_pretraining:
        cases = (
            *cases,
            *p2_pretraining_cases(
                argoverse2_pretraining_manifest=args.argoverse2_pretraining_manifest,
                argoverse2_pretraining_root=args.argoverse2_pretraining_root,
                kitti360_pretraining_manifest=args.kitti360_pretraining_manifest,
                kitti360_pretraining_root=args.kitti360_pretraining_root,
            ),
        )
    cases = _filter_cases(cases, selected_case_ids=args.case, selected_frameworks=args.framework)
    payload = run_trainability_smoke(
        cases,
        devices=args.device or ["auto"],
        learning_rate=args.learning_rate,
        image_size=tuple(args.image_size),
        context_dim=args.context_dim,
        num_diffusion_steps=args.num_diffusion_steps,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "rows": len(payload["rows"]), "status": payload["status"]}, sort_keys=True))
    return 0 if payload["status"] == "pass" else 1


def _filter_cases(
    cases: Sequence[TrainabilitySmokeCase],
    *,
    selected_case_ids: Sequence[str],
    selected_frameworks: Sequence[str],
) -> tuple[TrainabilitySmokeCase, ...]:
    selected_case_set = set(selected_case_ids)
    selected_framework_set = set(selected_frameworks)
    filtered: list[TrainabilitySmokeCase] = []
    for case in cases:
        if selected_case_set and case.case_id not in selected_case_set:
            continue
        frameworks = tuple(
            framework
            for framework in case.frameworks
            if not selected_framework_set or framework in selected_framework_set
        )
        if frameworks:
            filtered.append(case.with_frameworks(frameworks))
    if not filtered:
        raise ValueError("No trainability smoke cases selected")
    return tuple(filtered)


def _validate_case_paths(case: TrainabilitySmokeCase) -> None:
    if not Path(case.manifest_path).exists():
        raise FileNotFoundError(f"{case.case_id} manifest not found: {case.manifest_path}")
    if not Path(case.window_root).exists():
        raise FileNotFoundError(f"{case.case_id} window_root not found: {case.window_root}")
    if case.image_root is not None and not Path(case.image_root).exists():
        raise FileNotFoundError(f"{case.case_id} image_root not found: {case.image_root}")


def _run_one_step(
    case: TrainabilitySmokeCase,
    framework: str,
    *,
    device: str,
    learning_rate: float,
    image_size: tuple[int, int],
    context_dim: int,
    num_diffusion_steps: int,
    record_count: int,
) -> dict[str, Any]:
    cfg = _make_cfg(
        case,
        framework,
        image_size=image_size,
        context_dim=context_dim,
        num_diffusion_steps=num_diffusion_steps,
    )
    loader = build_dataloader(cfg, dataset_py="manifest_dataset")
    batch = next(iter(loader))
    model = build_framework(cfg).to(device)
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError(f"{framework} has no trainable parameters")
    before = [param.detach().clone() for param in params]
    optimizer = torch.optim.SGD(params, lr=learning_rate)
    optimizer.zero_grad(set_to_none=True)
    output = model.forward(batch)
    loss = output.get("action_loss")
    if loss is None:
        raise ValueError(f"{framework}.forward did not return action_loss")
    finite = bool(torch.isfinite(loss).detach().cpu())
    if not finite:
        raise ValueError(f"{framework} produced non-finite action_loss on {case.case_id}/{device}")
    loss.backward()
    grad_norm = _grad_norm(params)
    optimizer.step()
    parameter_delta = _parameter_delta(params, before)
    status = "pass" if finite and grad_norm > 0.0 and parameter_delta > 0.0 else "fail"
    first = batch[0]
    return {
        "case_id": case.case_id,
        "dataset": case.dataset,
        "manifest_path": case.manifest_path,
        "window_root": case.window_root,
        "framework": framework,
        "device": device,
        "records": record_count,
        "sample_id": str(first.get("sample_id", "")),
        "scene_id": str(first.get("scene_id", "")),
        "trainability_scope": str(first.get("trainability_scope", "trajectory_action")),
        "pretraining_task": str(first.get("pretraining_task", "")),
        "action_shape": list(first["action"].shape),
        "action_loss": round(float(loss.detach().cpu()), 8),
        "finite": finite,
        "backward_ok": grad_norm > 0.0,
        "grad_norm": round(grad_norm, 8),
        "parameter_delta": round(parameter_delta, 12),
        "status": status,
    }


def _make_cfg(
    case: TrainabilitySmokeCase,
    framework: str,
    *,
    image_size: tuple[int, int],
    context_dim: int,
    num_diffusion_steps: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        framework=SimpleNamespace(
            name=framework,
            action_horizon=3,
            action_dim=6,
            context_dim=context_dim,
            num_diffusion_steps=num_diffusion_steps,
        ),
        datasets=SimpleNamespace(
            vla_data=SimpleNamespace(
                manifest_path=case.manifest_path,
                window_root=case.window_root,
                image_root=case.image_root or case.window_root,
                image_size=image_size,
                include_state=True,
                per_device_batch_size=1,
                num_workers=0,
            )
        ),
    )


def _resolve_devices(devices: Sequence[str]) -> tuple[str, ...]:
    resolved: list[str] = []
    for device in devices:
        if device == "auto":
            _append_unique(resolved, "cpu")
            if torch.cuda.is_available():
                _append_unique(resolved, "cuda")
        elif device == "cuda_if_available":
            if torch.cuda.is_available():
                _append_unique(resolved, "cuda")
        elif device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
            _append_unique(resolved, "cuda")
        elif device == "cpu":
            _append_unique(resolved, "cpu")
        else:
            raise ValueError(f"unsupported device spec: {device}")
    if not resolved:
        raise ValueError("no devices selected")
    return tuple(resolved)


def _append_unique(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _grad_norm(params: Sequence[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is not None:
            total += float(param.grad.detach().norm().cpu())
    return total


def _parameter_delta(params: Sequence[torch.nn.Parameter], before: Sequence[torch.Tensor]) -> float:
    total = 0.0
    for param, old in zip(params, before, strict=True):
        total += float((param.detach().cpu() - old.cpu()).abs().sum())
    return total


if __name__ == "__main__":
    raise SystemExit(main())
