"""Build one public-safe review evidence bundle for StarVLA-Drive."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

# Keep the one-command public review path usable on local macOS environments
# where torch/numpy wheels may load duplicate OpenMP runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from starVLA.eval.official_benchmark_gates import (
    build_official_benchmark_gates,
    write_official_benchmark_gates,
)
from starVLA.eval.unified_leaderboard import (
    collect_fixture_smoke_eval_board,
    collect_official_benchmark_eval_board,
    write_unified_eval_board,
)
from starVLA.tools.audit_algorithm_dataset_traceability import (
    build_algorithm_dataset_traceability,
    write_algorithm_dataset_traceability,
)
from starVLA.tools.audit_drive_goal_readiness import build_drive_goal_readiness
from starVLA.tools.audit_dwc_sota_readiness import (
    build_dwc_sota_readiness,
    write_dwc_sota_readiness,
)
from starVLA.tools.audit_external_vla_sources import (
    build_external_vla_source_audit,
    write_external_vla_source_audit,
)
from starVLA.tools.audit_official_blockers import (
    build_official_blocker_preflight,
    write_official_blocker_preflight,
)
from starVLA.tools.audit_reproduction_fidelity import (
    build_reproduction_fidelity_audit,
    write_reproduction_fidelity_audit,
)
from starVLA.tools.audit_upstream_reproduction_readiness import (
    build_upstream_reproduction_readiness,
    write_upstream_reproduction_readiness,
)
from starVLA.tools.confirm_dwc_sota_suite import (
    build_dwc_sota_suite_confirmation,
    write_dwc_sota_suite_confirmation,
)
from starVLA.tools.export_algorithm_promotion_plan import (
    build_algorithm_promotion_plan,
    write_algorithm_promotion_plan,
)
from starVLA.tools.export_official_remediation_plan import (
    build_official_remediation_plan,
    write_official_remediation_plan,
)
from starVLA.tools.export_p2_dataset_remediation_plan import (
    build_p2_dataset_remediation_plan,
    write_p2_dataset_remediation_plan,
)
from starVLA.tools.export_reproduction_artifact_registry import (
    build_reproduction_artifact_registry,
    write_reproduction_artifact_registry,
)
from starVLA.tools.export_reproduction_candidate_queue import (
    build_reproduction_candidate_queue,
    write_reproduction_candidate_queue,
)
from starVLA.tools.export_reproduction_review_dossier import (
    build_reproduction_review_dossier,
    write_reproduction_review_dossier,
)
from starVLA.tools.export_review_state import (
    build_review_state,
    write_review_state,
)
from starVLA.tools.export_sota_training_matrix import (
    build_sota_training_matrix,
    write_sota_training_matrix,
)
from starVLA.tools.export_training_launch_matrix import (
    build_training_launch_matrix,
    write_training_launch_matrix,
)
from starVLA.tools.implementation_evidence_ledger import (
    build_implementation_evidence_ledger,
    write_implementation_evidence_ledger,
)
from starVLA.tools.run_trainability_smoke import (
    TrainabilitySmokeCase,
    all_public_trainability_cases,
    default_trainability_cases,
    run_trainability_smoke,
)
from starVLA.tools.validate_reproduction_artifact_overrides import (
    build_reproduction_artifact_override_validation,
    write_reproduction_artifact_override_validation,
)

FORMAT_VERSION = "starvla_drive_review_evidence_bundle_v1"


def build_review_evidence_bundle(
    output_dir: str | Path,
    *,
    include_p2: bool = True,
    selected_case_ids: Sequence[str] = (),
    selected_frameworks: Sequence[str] = (),
    devices: Sequence[str] = ("cpu",),
    recommended_preview: bool = True,
    navsim_metrics_path: str | Path | None = None,
    waymo_rfs_path: str | Path | None = None,
    waymo_submission_path: str | Path | None = None,
    bench2drive_score_path: str | Path | None = None,
    bench2drive_control_path: str | Path | None = None,
    dwc_audit_path: str | Path | None = None,
    reproduction_artifact_registry_path: str | Path | None = None,
    p2_pretraining_trainability_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run public fixture trainability/eval gates and write a review bundle.

    This is the one-command local review path. DWC or official metric artifacts
    can be supplied, but the default is public-safe and keeps official rows
    pending.
    """

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    cases = _filter_cases(
        all_public_trainability_cases() if include_p2 else default_trainability_cases(),
        selected_case_ids=selected_case_ids,
        selected_frameworks=selected_frameworks,
    )
    trainability_path = output / "trainability.json"
    trainability = run_trainability_smoke(cases, devices=devices)
    _write_json(trainability_path, trainability)

    fixture_eval_dir = output / "fixture_eval"
    fixture_records = list(collect_fixture_smoke_eval_board(fixture_eval_dir))
    official_records = list(
        collect_official_benchmark_eval_board(
            navsim_metrics_path=navsim_metrics_path,
            waymo_rfs_path=waymo_rfs_path,
            waymo_submission_path=waymo_submission_path,
            bench2drive_score_path=bench2drive_score_path,
            bench2drive_control_path=bench2drive_control_path,
        )
    )
    leaderboard_path = output / "leaderboard.json"
    leaderboard_md_path = output / "leaderboard.md"
    leaderboard = write_unified_eval_board(
        (*fixture_records, *official_records),
        output_json=leaderboard_path,
        output_md=leaderboard_md_path,
    )

    official_gates = build_official_benchmark_gates(
        navsim_metrics_path=navsim_metrics_path,
        waymo_rfs_path=waymo_rfs_path,
        waymo_submission_path=waymo_submission_path,
        bench2drive_score_path=bench2drive_score_path,
        bench2drive_control_path=bench2drive_control_path,
    )
    official_gates_path = output / "official_benchmark_gates.json"
    official_gates_md_path = output / "official_benchmark_gates.md"
    official_gates_payload = write_official_benchmark_gates(
        official_gates,
        output_json=official_gates_path,
        output_md=official_gates_md_path,
    )

    traceability_path = output / "algorithm_dataset_traceability.json"
    traceability_md_path = output / "algorithm_dataset_traceability.md"
    traceability = build_algorithm_dataset_traceability()
    write_algorithm_dataset_traceability(
        traceability,
        output_json=traceability_path,
        output_md=traceability_md_path,
    )

    external_sources_path = output / "external_vla_sources.json"
    external_sources_md_path = output / "external_vla_sources.md"
    external_sources = build_external_vla_source_audit(repo_root=".", require_clones=False)
    write_external_vla_source_audit(
        external_sources,
        output_json=external_sources_path,
        output_md=external_sources_md_path,
    )

    upstream_readiness_path = output / "upstream_reproduction_readiness.json"
    upstream_readiness_md_path = output / "upstream_reproduction_readiness.md"
    upstream_readiness = build_upstream_reproduction_readiness(repo_root=".")
    write_upstream_reproduction_readiness(
        upstream_readiness,
        output_json=upstream_readiness_path,
        output_md=upstream_readiness_md_path,
    )

    launch_matrix_path = output / "training_launch_matrix.json"
    launch_matrix_md_path = output / "training_launch_matrix.md"
    launch_matrix = build_training_launch_matrix(output_root=str(output), device=devices[-1] if devices else "cpu")
    write_training_launch_matrix(
        launch_matrix,
        output_json=launch_matrix_path,
        output_md=launch_matrix_md_path,
    )

    ledger_path = output / "implementation_evidence_ledger.json"
    ledger_md_path = output / "implementation_evidence_ledger.md"
    ledger = build_implementation_evidence_ledger(
        trainability_artifacts=(trainability_path,),
        leaderboard_artifacts=(leaderboard_path,),
        official_gates_artifact=official_gates_path,
        required_trainability_scope="public_fixture",
        recommended_preview=recommended_preview,
    )
    write_implementation_evidence_ledger(ledger, output_json=ledger_path, output_md=ledger_md_path)

    official_blockers_path = output / "official_blockers.json"
    official_blockers_md_path = output / "official_blockers.md"
    official_blockers = build_official_blocker_preflight(
        navsim_metrics_path=navsim_metrics_path,
        waymo_rfs_path=waymo_rfs_path,
        waymo_submission_path=waymo_submission_path,
        bench2drive_score_path=bench2drive_score_path,
        bench2drive_control_path=bench2drive_control_path,
    )
    write_official_blocker_preflight(
        official_blockers,
        output_json=official_blockers_path,
        output_md=official_blockers_md_path,
    )

    remediation_path = output / "official_remediation_plan.json"
    remediation_md_path = output / "official_remediation_plan.md"
    remediation = build_official_remediation_plan(official_blockers)
    write_official_remediation_plan(remediation, output_json=remediation_path, output_md=remediation_md_path)

    p2_remediation_path = output / "p2_dataset_remediation_plan.json"
    p2_remediation_md_path = output / "p2_dataset_remediation_plan.md"
    p2_remediation = None
    if dwc_audit_path is not None:
        with Path(dwc_audit_path).open("r", encoding="utf-8") as handle:
            dwc_audit_payload = json.load(handle)
        if isinstance(dwc_audit_payload, dict):
            p2_remediation = build_p2_dataset_remediation_plan(dwc_audit_payload)
            write_p2_dataset_remediation_plan(
                p2_remediation,
                output_json=p2_remediation_path,
                output_md=p2_remediation_md_path,
            )

    sota_path = output / "sota_readiness.json"
    sota_md_path = output / "sota_readiness.md"
    sota_readiness = build_dwc_sota_readiness(
        trainability_artifacts=(trainability_path,),
        leaderboard_artifacts=(leaderboard_path,),
        official_gates_artifact=official_gates_path,
        dwc_audit_artifact=dwc_audit_path,
        official_blockers_artifact=official_blockers_path,
        required_trainability_scope="public_fixture",
    )
    write_dwc_sota_readiness(sota_readiness, output_json=sota_path, output_md=sota_md_path)

    promotion_path = output / "algorithm_promotion_plan.json"
    promotion_md_path = output / "algorithm_promotion_plan.md"
    promotion = build_algorithm_promotion_plan(sota_readiness, remediation)
    write_algorithm_promotion_plan(promotion, output_json=promotion_path, output_md=promotion_md_path)

    reproduction_dossier_dir = output / "reproduction_dossiers"
    reproduction_dossier_json_path = reproduction_dossier_dir / "reproduction_review_dossier.json"
    reproduction_dossier = build_reproduction_review_dossier(output_dir=reproduction_dossier_dir)
    reproduction_dossier_artifacts = write_reproduction_review_dossier(
        reproduction_dossier,
        output_dir=reproduction_dossier_dir,
        output_json=reproduction_dossier_json_path,
    )

    overrides_source_path = (
        Path(reproduction_artifact_registry_path)
        if reproduction_artifact_registry_path is not None
        else Path(reproduction_dossier_artifacts["override_template_json"])
    )
    reproduction_registry_overrides = _load_optional_json(overrides_source_path)
    override_validation_path = output / "reproduction_override_validation.json"
    override_validation_md_path = output / "reproduction_override_validation.md"
    override_validation = build_reproduction_artifact_override_validation(
        reproduction_registry_overrides or {},
    )
    write_reproduction_artifact_override_validation(
        override_validation,
        output_json=override_validation_path,
        output_md=override_validation_md_path,
    )

    registry_path = output / "reproduction_artifact_registry.json"
    registry_md_path = output / "reproduction_artifact_registry.md"
    reproduction_registry = build_reproduction_artifact_registry(overrides=reproduction_registry_overrides)
    write_reproduction_artifact_registry(
        reproduction_registry,
        output_json=registry_path,
        output_md=registry_md_path,
    )

    sota_training_path = output / "sota_training_matrix.json"
    sota_training_md_path = output / "sota_training_matrix.md"
    sota_training = build_sota_training_matrix(
        sota_readiness=sota_readiness,
        algorithm_promotion=promotion,
        artifact_registry=reproduction_registry,
        output_root=str(output),
        device=devices[-1] if devices else "cpu",
    )
    write_sota_training_matrix(
        sota_training,
        output_json=sota_training_path,
        output_md=sota_training_md_path,
    )

    candidate_queue_path = output / "reproduction_candidate_queue.json"
    candidate_queue_md_path = output / "reproduction_candidate_queue.md"
    candidate_queue = build_reproduction_candidate_queue(
        sota_training_matrix=sota_training,
        artifact_registry=reproduction_registry,
        official_blockers=official_blockers,
    )
    write_reproduction_candidate_queue(
        candidate_queue,
        output_json=candidate_queue_path,
        output_md=candidate_queue_md_path,
    )

    fidelity_path = output / "reproduction_fidelity.json"
    fidelity_md_path = output / "reproduction_fidelity.md"
    reproduction_fidelity = build_reproduction_fidelity_audit(
        sota_training_matrix=sota_training,
        official_gates=official_gates_payload,
        artifact_registry=reproduction_registry,
    )
    write_reproduction_fidelity_audit(
        reproduction_fidelity,
        output_json=fidelity_path,
        output_md=fidelity_md_path,
    )

    p2_pretraining_trainability = _load_optional_json(p2_pretraining_trainability_path)
    review_state_path = output / "review_state.json"
    review_state_md_path = output / "review_state.md"
    review_state = build_review_state(
        sota_readiness=sota_readiness,
        launch_environment=launch_matrix,
        p2_remediation=p2_remediation,
        official_blockers=official_blockers,
        p2_pretraining_trainability=p2_pretraining_trainability,
    )
    write_review_state(review_state, output_json=review_state_path, output_md=review_state_md_path)

    goal_readiness_path = output / "goal_readiness.json"
    goal_readiness = build_drive_goal_readiness(
        review_state=review_state,
        sota_training_matrix=sota_training,
        p2_pretraining_trainability=p2_pretraining_trainability,
        implementation_ledger=ledger,
    )
    _write_json(goal_readiness_path, goal_readiness)

    confirmation_path = output / "dwc_sota_suite_confirmation.json"
    confirmation_md_path = output / "dwc_sota_suite_confirmation.md"
    confirmation = build_dwc_sota_suite_confirmation(
        sota_training_matrix=sota_training,
        leaderboard=leaderboard,
        official_gates=official_gates_payload,
        reproduction_fidelity=reproduction_fidelity,
        goal_readiness=goal_readiness,
        p2_pretraining_trainability=p2_pretraining_trainability,
    )
    write_dwc_sota_suite_confirmation(
        confirmation,
        output_json=confirmation_path,
        output_md=confirmation_md_path,
    )

    bundle = {
        "format": FORMAT_VERSION,
        "output_dir": str(output),
        "recommended_preview": recommended_preview,
        "include_p2": include_p2,
        "selected_case_ids": list(selected_case_ids),
        "selected_frameworks": list(selected_frameworks),
        "devices": list(devices),
        "artifacts": {
            "trainability": str(trainability_path),
            "leaderboard_json": str(leaderboard_path),
            "leaderboard_md": str(leaderboard_md_path),
            "official_gates_json": str(official_gates_path),
            "official_gates_md": str(official_gates_md_path),
            "algorithm_traceability_json": str(traceability_path),
            "algorithm_traceability_md": str(traceability_md_path),
            "external_vla_sources_json": str(external_sources_path),
            "external_vla_sources_md": str(external_sources_md_path),
            "upstream_reproduction_readiness_json": str(upstream_readiness_path),
            "upstream_reproduction_readiness_md": str(upstream_readiness_md_path),
            "training_launch_matrix_json": str(launch_matrix_path),
            "training_launch_matrix_md": str(launch_matrix_md_path),
            "implementation_ledger_json": str(ledger_path),
            "implementation_ledger_md": str(ledger_md_path),
            "official_blockers_json": str(official_blockers_path),
            "official_blockers_md": str(official_blockers_md_path),
            "official_remediation_json": str(remediation_path),
            "official_remediation_md": str(remediation_md_path),
            **({"dwc_audit_json": str(dwc_audit_path)} if dwc_audit_path is not None else {}),
            **(
                {"p2_pretraining_trainability_json": str(p2_pretraining_trainability_path)}
                if p2_pretraining_trainability_path is not None
                else {}
            ),
            **(
                {
                    "p2_remediation_json": str(p2_remediation_path),
                    "p2_remediation_md": str(p2_remediation_md_path),
                }
                if p2_remediation is not None
                else {}
            ),
            "sota_readiness_json": str(sota_path),
            "sota_readiness_md": str(sota_md_path),
            "algorithm_promotion_json": str(promotion_path),
            "algorithm_promotion_md": str(promotion_md_path),
            "sota_training_matrix_json": str(sota_training_path),
            "sota_training_matrix_md": str(sota_training_md_path),
            "reproduction_candidate_queue_json": str(candidate_queue_path),
            "reproduction_candidate_queue_md": str(candidate_queue_md_path),
            "reproduction_dossier_dir": str(reproduction_dossier_dir),
            "reproduction_dossier_json": reproduction_dossier_artifacts["index_json"],
            "reproduction_dossier_md": reproduction_dossier_artifacts["index_md"],
            "reproduction_dossier_overrides_template_json": reproduction_dossier_artifacts[
                "override_template_json"
            ],
            "reproduction_override_validation_json": str(override_validation_path),
            "reproduction_override_validation_md": str(override_validation_md_path),
            "reproduction_artifact_registry_json": str(registry_path),
            "reproduction_artifact_registry_md": str(registry_md_path),
            "reproduction_fidelity_json": str(fidelity_path),
            "reproduction_fidelity_md": str(fidelity_md_path),
            **(
                {"reproduction_artifact_registry_overrides_json": str(reproduction_artifact_registry_path)}
                if reproduction_artifact_registry_path is not None
                else {}
            ),
            "review_state_json": str(review_state_path),
            "review_state_md": str(review_state_md_path),
            "goal_readiness_json": str(goal_readiness_path),
            "dwc_sota_suite_confirmation_json": str(confirmation_path),
            "dwc_sota_suite_confirmation_md": str(confirmation_md_path),
        },
        "summary": {
            "trainability_status": trainability["status"],
            "trainability_rows": len(trainability["rows"]),
            "leaderboard_rows": len(leaderboard),
            "official_ready": official_gates_payload["summary"]["official_ready"],
            "official_pending": official_gates_payload["summary"]["official_pending"],
            "invalid_official_artifacts": official_gates_payload["summary"]["invalid_artifacts"],
            "algorithm_traceability_status": traceability["status"],
            "algorithm_traceability_ready": traceability["summary"]["ready"],
            "algorithm_traceability_issues": traceability["summary"]["issues"],
            "external_vla_open_source_sources": external_sources["summary"]["open_source_sources"],
            "external_vla_registered_frameworks": external_sources["summary"]["registered_frameworks"],
            "external_vla_pending_public_code": external_sources["summary"]["pending_public_code"],
            "upstream_reproduction_cloned_sources": upstream_readiness["summary"]["cloned_sources"],
            "upstream_reproduction_faithful_candidates": upstream_readiness["summary"]["faithful_candidates"],
            "upstream_reproduction_artifact_needed": upstream_readiness["summary"][
                "faithful_candidates_needing_artifacts"
            ],
            "upstream_reproduction_partial_candidates": upstream_readiness["summary"]["partial_candidates"],
            "upstream_reproduction_source_reference_only": upstream_readiness["summary"]["source_reference_only"],
            "training_launch_datasets": launch_matrix["summary"]["datasets"],
            "training_launch_algorithm_rows": launch_matrix["summary"]["algorithm_rows"],
            "training_launch_ready_algorithm_rows": launch_matrix["summary"]["ready_algorithm_rows"],
            "official_blockers_ready": official_blockers["summary"]["ready"],
            "official_blockers_blocked": official_blockers["summary"]["blocked"],
            "official_remediation_steps": remediation["summary"]["remediation_steps"],
            **(
                {
                    "p2_remediation_blocked": p2_remediation["summary"]["blocked"],
                    "p2_remediation_standard_candidate_found": p2_remediation["summary"][
                        "standard_candidate_found"
                    ],
                }
                if p2_remediation is not None
                else {}
            ),
            **(
                {
                    "p2_pretraining_cases": p2_pretraining_trainability.get("summary", {}).get("cases", 0),
                    "p2_pretraining_passed": p2_pretraining_trainability.get("summary", {}).get("passed", 0),
                    "p2_pretraining_failed": p2_pretraining_trainability.get("summary", {}).get("failed", 0),
                }
                if p2_pretraining_trainability is not None
                else {}
            ),
            "sota_real_trainable_frameworks": sota_readiness["summary"]["real_trainable_frameworks"],
            "sota_metric_comparable_frameworks": sota_readiness["summary"]["official_metric_comparable_frameworks"],
            "sota_claim_ready_frameworks": sota_readiness["summary"]["sota_claim_ready_frameworks"],
            "promotion_official_metric_blocked": promotion["summary"]["official_metric_blocked"],
            "promotion_metric_ready_claim_review": promotion["summary"]["metric_ready_claim_review"],
            "promotion_debug_transfer_required": promotion["summary"]["debug_only_transfer_required"],
            "sota_training_ready": sota_training["summary"]["sota_training_ready"],
            "sota_training_claim_level_pending_review": sota_training["summary"][
                "claim_level_pending_review"
            ],
            "sota_training_official_metric_pending": sota_training["summary"]["official_metric_pending"],
            "reproduction_candidate_review_needed": candidate_queue["summary"]["candidate_review_needed"],
            "reproduction_candidate_official_metric_needed": candidate_queue["summary"]["official_metric_needed"],
            "reproduction_candidate_transfer_metric_needed": candidate_queue["summary"]["transfer_metric_needed"],
            "reproduction_dossier_frameworks": reproduction_dossier["summary"]["frameworks"],
            "reproduction_dossier_pending_review": reproduction_dossier["summary"]["pending_review"],
            "reproduction_override_ready_for_registry": override_validation["summary"]["ready_for_registry"],
            "reproduction_override_pending_evidence": override_validation["summary"]["pending_evidence"],
            "faithful_reproduction_ready": reproduction_fidelity["summary"]["faithful_reproduction_ready"],
            "faithful_reproduction_blocked": reproduction_fidelity["summary"]["blocked"],
            "review_state_status": review_state["summary"]["review_state_status"],
            "review_state_all_trainsets": review_state["summary"]["all_trainsets_trainable_status"],
            "review_state_horizontal_comparison": review_state["summary"]["horizontal_comparison_status"],
            "goal_readiness_status": goal_readiness["overall_status"],
            "dwc_sota_suite_confirmation_status": confirmation["status"],
            **ledger["summary"],
        },
    }
    bundle_path = output / "bundle.json"
    _write_json(bundle_path, bundle)
    bundle["artifacts"]["bundle_json"] = str(bundle_path)
    _write_json(bundle_path, bundle)
    return bundle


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
        raise ValueError("No review evidence trainability cases selected")
    return tuple(filtered)


def _load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"review evidence artifact must be a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA-Drive public review evidence bundle.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-include-p2", action="store_true")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--framework", action="append", default=[])
    parser.add_argument("--device", action="append", default=["cpu"])
    parser.add_argument("--locked-plan", action="store_true", help="Use the review lock instead of recommended preview.")
    parser.add_argument("--navsim-metrics")
    parser.add_argument("--waymo-rfs")
    parser.add_argument("--waymo-submission")
    parser.add_argument("--bench2drive-score")
    parser.add_argument("--bench2drive-control-export")
    parser.add_argument("--dwc-audit")
    parser.add_argument("--reproduction-artifact-registry")
    parser.add_argument("--p2-pretraining-trainability")
    args = parser.parse_args(argv)

    bundle = build_review_evidence_bundle(
        args.output_dir,
        include_p2=not args.no_include_p2,
        selected_case_ids=args.case,
        selected_frameworks=args.framework,
        devices=args.device,
        recommended_preview=not args.locked_plan,
        navsim_metrics_path=args.navsim_metrics,
        waymo_rfs_path=args.waymo_rfs,
        waymo_submission_path=args.waymo_submission,
        bench2drive_score_path=args.bench2drive_score,
        bench2drive_control_path=args.bench2drive_control_export,
        dwc_audit_path=args.dwc_audit,
        reproduction_artifact_registry_path=args.reproduction_artifact_registry,
        p2_pretraining_trainability_path=args.p2_pretraining_trainability,
    )
    print(json.dumps(bundle["summary"], sort_keys=True))
    return 0 if bundle["summary"]["trainability_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
