"""Native autonomous-driving folder layout for review."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class NativeLayoutEntry:
    path: str
    owner: str
    purpose: str
    review_status: str
    must_exist: bool
    next_evidence: tuple[str, ...]


NATIVE_LAYOUT_PLAN: tuple[NativeLayoutEntry, ...] = (
    NativeLayoutEntry(
        path="starVLA/canonical/",
        owner="canonical contract",
        purpose="CanonicalDrivingWindow schema, manifest I/O, validators, coordinate transforms, and metrics.",
        review_status="implemented_native_contract",
        must_exist=True,
        next_evidence=(
            "keep schema and manifest round-trip tests green",
            "do not add dataset-specific dependencies to canonical modules",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/adapters/",
        owner="dataset conversion",
        purpose="Dataset bridges for py123d, NAVSIM, nuScenes, Waymo E2E, Bench2Drive, and record JSONL.",
        review_status="implemented_public_and_dwc_planned",
        must_exist=True,
        next_evidence=(
            "scale Waymo semantic proto conversion beyond a tiny train shard",
            "scale Bench2Drive route/measurement conversion beyond a tiny archive cap",
            "keep py123d outside the training runtime",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/dataloader/manifest_dataset.py",
        owner="training data runtime",
        purpose="StarVLA-native manifest dataset that turns canonical windows into model batches.",
        review_status="implemented_public_fixture_trainable",
        must_exist=True,
        next_evidence=(
            "keep every public non-private fixture trainable",
            "extend stats and transforms only through canonical batch fields",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/dataloader/manifest_collate.py",
        owner="training data runtime",
        purpose="Batch collation, masks, and metadata handling for trajectory-action training.",
        review_status="implemented_public_fixture_trainable",
        must_exist=True,
        next_evidence=(
            "preserve route, language, and world-target metadata through collate",
            "keep shape tests CPU-safe",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/model/modules/scene_encoder.py",
        owner="model context",
        purpose="DrivingSceneEncoder that fuses camera, map, route, ego, agent, world, and language context.",
        review_status="implemented_contract_smoke",
        must_exist=True,
        next_evidence=(
            "wire heavier Qwen/Gemma/CosmosReason recipes after review lock",
            "keep adapters out of model modules",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/model/modules/trajectory_head.py",
        owner="model action head",
        purpose="Shared ego-frame trajectory prediction head for direct VLA and baseline planners.",
        review_status="implemented_contract_smoke",
        must_exist=True,
        next_evidence=(
            "add real-data loss gates for each promoted algorithm",
            "keep raw controls as deployment or adapter targets",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/model/modules/diffusion_trajectory_head.py",
        owner="model action head",
        purpose="Diffusion/flow-style trajectory head used by Open X-AV/DiffusionLTF-compatible planners.",
        review_status="implemented_contract_smoke",
        must_exist=True,
        next_evidence=(
            "scale Waymo shard finite-loss gate beyond the tiny cap",
            "run optional official protobuf/RFS packaging in a Waymo SDK runtime",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/model/framework/reproductions/",
        owner="algorithm zoo",
        purpose="Registered framework.name entries for baseline, direct VLA, diffusion, WMA, and reasoning families.",
        review_status="implemented_compatibility_skeletons",
        must_exist=True,
        next_evidence=(
            "promote only review-approved algorithms into first-class implementations",
            "separate smoke compatibility from faithful reproduction claims",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/eval/",
        owner="benchmark and metrics",
        purpose="NAVSIM, Waymo, nuScenes, Bench2Drive, generic metrics, and latency evaluation hooks.",
        review_status="implemented_smoke_pending_official_metric_artifacts",
        must_exist=True,
        next_evidence=(
            "produce official NAVSIM PDMS/EPDMS artifact",
            "produce Waymo official protobuf/RFS and Bench2Drive closed-loop artifacts before claims",
        ),
    ),
    NativeLayoutEntry(
        path="starVLA/tools/",
        owner="conversion and validation CLI",
        purpose="Manifest builders, dataset probes, review packet export, validation, and visualization tools.",
        review_status="implemented_planning_and_smoke_tools",
        must_exist=True,
        next_evidence=(
            "keep DWC commands environment-variable based",
            "keep review packet generated from structured sources",
        ),
    ),
    NativeLayoutEntry(
        path="deployment/",
        owner="runtime contract",
        purpose="Trajectory/control request records and trajectory-to-control conversion utilities.",
        review_status="implemented_contract_smoke",
        must_exist=True,
        next_evidence=(
            "connect benchmark agents after official metric gates",
            "keep control conversion separate from the shared trajectory label",
        ),
    ),
    NativeLayoutEntry(
        path="examples/NAVSIM/",
        owner="public dataset example",
        purpose="NAVSIM/OpenScene fixture, train configs, and official agent config entrypoint.",
        review_status="public_fixture_trainable_dwc_official_metric_gate_passed",
        must_exist=True,
        next_evidence=(
            "rerun official NAVSIM devkit metric gate for every promoted checkpoint/config",
            "keep PDMS/EPDMS artifact paths outside committed defaults",
        ),
    ),
    NativeLayoutEntry(
        path="examples/nuScenes/",
        owner="public dataset example",
        purpose="nuScenes fixture and direct-VLA/WMA smoke train configs.",
        review_status="public_fixture_trainable_dwc_tiny_gate_passed",
        must_exist=True,
        next_evidence=(
            "expand beyond two CAM_FRONT real-data windows",
            "add debug open-loop ADE/FDE smoke",
        ),
    ),
    NativeLayoutEntry(
        path="examples/WaymoE2E/",
        owner="public dataset example",
        purpose="Waymo E2E fixture plus diffusion and CoWorld-compatible smoke configs.",
        review_status="public_fixture_trainable_dwc_export_smoke_passed",
        must_exist=True,
        next_evidence=(
            "scale semantic proto conversion beyond the tiny train shard",
            "validate official protobuf/RFS packaging in a Waymo SDK runtime",
        ),
    ),
    NativeLayoutEntry(
        path="examples/Bench2Drive/",
        owner="public dataset example",
        purpose="Bench2Drive fixture plus UniDriveVLA and VLAWorld-compatible smoke configs.",
        review_status="public_fixture_trainable_dwc_route_and_control_export_passed",
        must_exist=True,
        next_evidence=(
            "increase real route/sample limits beyond the tiny gate",
            "keep CARLA closed-loop scoring as a separate metric gate",
        ),
    ),
    NativeLayoutEntry(
        path="examples/PandaSet/",
        owner="public P2 dataset example",
        purpose="PandaSet fixture for py123d-row or native one-scene expansion after the P2 gate is promoted.",
        review_status="public_fixture_trainable_dwc_py123d_tiny_gate_passed",
        must_exist=True,
        next_evidence=(
            "expand beyond the two-window py123d gate",
            "summarize camera/lidar availability on larger real manifests",
        ),
    ),
    NativeLayoutEntry(
        path="examples/Argoverse2/",
        owner="public P2 dataset example",
        purpose="AV2 fixture for broader py123d expansion through the shared canonical contract.",
        review_status="public_fixture_trainable_standard_dwc_root_missing",
        must_exist=True,
        next_evidence=(
            "locate or extract a standard AV2 sensor root",
            "validate camera/map/trajectory field availability",
        ),
    ),
    NativeLayoutEntry(
        path="examples/nuPlan/",
        owner="public P2 dataset example",
        purpose="Route/map-heavy nuPlan fixture for py123d or future native raw-builder work.",
        review_status="public_fixture_trainable_dwc_root_detected_py123d_pending",
        must_exist=True,
        next_evidence=(
            "export one py123d or native route/map row fixture",
            "decide py123d row fixture versus native helper after review",
        ),
    ),
    NativeLayoutEntry(
        path="examples/KITTI360/",
        owner="public P2 dataset example",
        purpose="KITTI-360 fixture for perception/world-model pretraining smoke.",
        review_status="public_fixture_trainable_standard_raw_root_unconfirmed",
        must_exist=True,
        next_evidence=(
            "confirm a standard raw KITTI-360 root",
            "export one py123d row fixture",
            "validate world/perception availability flags",
        ),
    ),
)


def layout_paths(entries: Iterable[NativeLayoutEntry] = NATIVE_LAYOUT_PLAN) -> tuple[str, ...]:
    return tuple(entry.path for entry in entries)


def layout_tree(entries: Iterable[NativeLayoutEntry] = NATIVE_LAYOUT_PLAN) -> str:
    tree: dict[str, dict[str, object]] = {}
    planned_paths: set[tuple[str, ...]] = set()
    for entry in entries:
        parts = tuple(part for part in entry.path.strip("/").split("/") if part)
        cursor = tree
        for part in parts:
            cursor = cursor.setdefault(part, {})  # type: ignore[assignment]
        if not entry.must_exist:
            planned_paths.add(parts)
    return "\n".join(_render_tree_lines(tree, planned_paths=planned_paths))


def _render_tree_lines(
    tree: dict[str, dict[str, object]],
    *,
    planned_paths: set[tuple[str, ...]],
    prefix: tuple[str, ...] = (),
    indent: str = "",
) -> tuple[str, ...]:
    lines: list[str] = []
    for name, children in tree.items():
        path = (*prefix, name)
        suffix = "  # planned" if path in planned_paths else ""
        display_name = name if "." in name else f"{name}/"
        lines.append(f"{indent}{display_name}{suffix}")
        lines.extend(
            _render_tree_lines(
                children,
                planned_paths=planned_paths,
                prefix=path,
                indent=indent + "  ",
            )
        )
    return tuple(lines)


def markdown_table(entries: Iterable[NativeLayoutEntry] = NATIVE_LAYOUT_PLAN) -> str:
    rows = [
        "| Path | Owner | Purpose | Status | Next Evidence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        next_evidence = "<br>".join(entry.next_evidence)
        rows.append(
            "| "
            f"`{entry.path}` | "
            f"{entry.owner} | "
            f"{entry.purpose} | "
            f"{entry.review_status} | "
            f"{next_evidence} |"
        )
    return "\n".join(rows)
