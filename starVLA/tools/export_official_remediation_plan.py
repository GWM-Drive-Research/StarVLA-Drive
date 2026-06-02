"""Export a remediation plan for blocked official benchmark gates."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starVLA.reproduction_plan import REPRODUCTION_PLAN

FORMAT_VERSION = "starvla_official_remediation_plan_v1"

PHASE_ORDER = {"data": 0, "runtime": 1, "artifact": 2, "metric": 3, "review": 4}


@dataclass(frozen=True)
class RemediationTemplate:
    step_id: str
    gate_id: str
    phase: str
    title: str
    blocker_prefixes: tuple[str, ...]
    commands: tuple[str, ...]
    expected_artifacts: tuple[str, ...]
    done_check: tuple[str, ...]


TEMPLATES: tuple[RemediationTemplate, ...] = (
    RemediationTemplate(
        step_id="W0-waymo-sdk-runtime",
        gate_id="waymo_official_rfs",
        phase="runtime",
        title="Install or point at a Waymo E2ED SDK runtime that exposes data and submission protos.",
        blocker_prefixes=("missing_waymo_e2e_data_proto", "missing_waymo_e2e_submission_proto"),
        commands=(
            "python3 - <<'PY'\n"
            "import importlib\n"
            "for name in ('waymo_open_dataset.protos.end_to_end_driving_data_pb2', "
            "'waymo_open_dataset.protos.end_to_end_driving_submission_pb2'):\n"
            "    importlib.import_module(name)\n"
            "    print(name, 'OK')\n"
            "PY",
            "python3 -m starVLA.eval.waymo_e2e_export "
            "--manifest \"$STARVLA_DWC_WORKDIR/waymo-e2e/manifest/manifest.jsonl\" "
            "--output \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin\" "
            "--format pb --sdk-path \"$WAYMO_OPEN_DATASET_SDK_PATH\" "
            "--method-name starvla_waymo_e2e_smoke --overwrite",
            "python3 -m starVLA.tools.audit_official_blockers "
            "--waymo-root \"$DWC_WAYMO_E2E_ROOT\" "
            "--waymo-submission \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin\" "
            "--waymo-sdk-path \"$WAYMO_OPEN_DATASET_SDK_PATH\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_blockers_latest.json\"",
        ),
        expected_artifacts=(
            "$WAYMO_OPEN_DATASET_SDK_PATH or active Python environment with E2ED data/submission protos",
            "$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin",
            "$STARVLA_DWC_WORKDIR/official_blockers_latest.json",
        ),
        done_check=(
            "waymo_open_dataset.protos.end_to_end_driving_submission_pb2 imports successfully",
            "Waymo protobuf submission export writes at least one prediction",
            "official blocker gate no longer contains missing_waymo_e2e_data_proto "
            "or missing_waymo_e2e_submission_proto",
        ),
    ),
    RemediationTemplate(
        step_id="W1-waymo-rfs",
        gate_id="waymo_official_rfs",
        phase="metric",
        title="Score the exported Waymo E2ED submission with official RFS/challenge tooling.",
        blocker_prefixes=("missing_waymo_rfs_artifact", "invalid_waymo_rfs_artifact"),
        commands=(
            "# Run the official Waymo E2ED/RFS scorer outside StarVLA and write $WAYMO_RFS_RAW_JSON.",
            "python3 -m starVLA.eval.waymo_rfs_artifact \"$WAYMO_RFS_RAW_JSON\" "
            "--split \"${WAYMO_E2E_SPLIT:-unknown}\" "
            "--claim-scope official "
            "--output \"$WAYMO_RFS_ARTIFACT\"",
            "python3 -m starVLA.eval.official_benchmark_gates "
            "--waymo-rfs \"$WAYMO_RFS_ARTIFACT\" "
            "--waymo-submission \"$STARVLA_DWC_WORKDIR/waymo-e2e/waymo_submission.bin\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.json\" "
            "--output-md \"$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.md\"",
            "python3 -m starVLA.tools.audit_dwc_sota_readiness "
            "--official-gates-artifact \"$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.json\" "
            "--official-blockers-artifact \"$STARVLA_DWC_WORKDIR/official_blockers_latest.json\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/dwc_sota_readiness_latest.json\"",
        ),
        expected_artifacts=(
            "$WAYMO_RFS_RAW_JSON from official Waymo E2ED/RFS scoring",
            "$WAYMO_RFS_ARTIFACT normalized as starvla_waymo_rfs_artifact_v1",
            "$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.json",
            "$STARVLA_DWC_WORKDIR/dwc_sota_readiness_latest.json",
        ),
        done_check=(
            "$WAYMO_RFS_ARTIFACT has format=starvla_waymo_rfs_artifact_v1 and claim_scope=official",
            "official benchmark gates mark Waymo E2E/WOD-E2E as official_metric_ready",
            "SOTA readiness changes Waymo rows from schema_ready_metric_pending to official_metric_comparable",
        ),
    ),
    RemediationTemplate(
        step_id="B0-bench2drive-runtime",
        gate_id="bench2drive_carla_closed_loop",
        phase="runtime",
        title="Provide CARLA and Bench2Drive runtime paths for closed-loop evaluation.",
        blocker_prefixes=("missing_carla_runtime", "missing_bench2drive_runtime"),
        commands=(
            "test -d \"$CARLA_ROOT\" && test -d \"$BENCH2DRIVE_ROOT\"",
            "python3 -m starVLA.tools.audit_official_blockers "
            "--carla-root \"$CARLA_ROOT\" "
            "--bench2drive-root \"$BENCH2DRIVE_ROOT\" "
            "--bench2drive-control-export \"$BENCH2DRIVE_CONTROL_EXPORT\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_blockers_latest.json\"",
        ),
        expected_artifacts=(
            "$CARLA_ROOT",
            "$BENCH2DRIVE_ROOT",
            "$STARVLA_DWC_WORKDIR/official_blockers_latest.json",
        ),
        done_check=(
            "official blocker gate no longer contains missing_carla_runtime or missing_bench2drive_runtime",
            "Bench2Drive control export remains valid before launching CARLA",
        ),
    ),
    RemediationTemplate(
        step_id="B1-bench2drive-score",
        gate_id="bench2drive_carla_closed_loop",
        phase="metric",
        title="Run Bench2Drive/CARLA closed-loop scoring and normalize the score artifact.",
        blocker_prefixes=("missing_bench2drive_score_artifact", "official_artifact_invalid"),
        commands=(
            "# Run the Bench2Drive/CARLA evaluator with $BENCH2DRIVE_CONTROL_EXPORT and write $BENCH2DRIVE_SCORE_JSON.",
            "python3 -m starVLA.eval.bench2drive_score_artifact "
            "\"$BENCH2DRIVE_SCORE_JSON\" "
            "--split bench2drive --claim-scope official "
            "--output \"$BENCH2DRIVE_SCORE_ARTIFACT\"",
            "python3 -m starVLA.eval.official_benchmark_gates "
            "--bench2drive-score \"$BENCH2DRIVE_SCORE_ARTIFACT\" "
            "--bench2drive-control-export \"$BENCH2DRIVE_CONTROL_EXPORT\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.json\" "
            "--output-md \"$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.md\"",
        ),
        expected_artifacts=(
            "$BENCH2DRIVE_SCORE_JSON from CARLA closed-loop runtime",
            "$BENCH2DRIVE_SCORE_ARTIFACT with starvla_bench2drive_score_artifact_v1 format",
            "$BENCH2DRIVE_CONTROL_EXPORT validated by starVLA.eval.bench2drive_eval",
            "$STARVLA_DWC_WORKDIR/official_benchmark_gates_latest.json",
        ),
        done_check=(
            "Bench2Drive score artifact has metric_scope=official_bench2drive_closed_loop",
            "Bench2Drive control export validates before the official benchmark gate is rebuilt",
            "official benchmark gates mark Bench2Drive as official_metric_ready",
        ),
    ),
    RemediationTemplate(
        step_id="B2-bench2drive-control-export",
        gate_id="bench2drive_carla_closed_loop",
        phase="artifact",
        title="Regenerate a valid Bench2Drive control export from the canonical route manifest.",
        blocker_prefixes=("missing_or_invalid_bench2drive_control_export", "missing_bench2drive_control_export"),
        commands=(
            "python3 -m starVLA.eval.bench2drive_eval export-control-jsonl "
            "\"$STARVLA_DWC_WORKDIR/bench2drive/manifest/manifest.jsonl\" "
            "--output \"$BENCH2DRIVE_CONTROL_EXPORT\" "
            "--model-name starvla_bench2drive_bridge",
            "python3 -m starVLA.eval.bench2drive_eval validate-control-jsonl \"$BENCH2DRIVE_CONTROL_EXPORT\"",
        ),
        expected_artifacts=("$BENCH2DRIVE_CONTROL_EXPORT",),
        done_check=("validate-control-jsonl reports ok=true and records > 0",),
    ),
    RemediationTemplate(
        step_id="P2-av2-standard-root",
        gate_id="av2_standard_sensor_root",
        phase="data",
        title="Locate or extract a standard Argoverse 2 sensor root.",
        blocker_prefixes=("missing_av2_root", "missing_av2_standard_sensor_split"),
        commands=(
            "find \"$DWC_AV2_SEARCH_ROOT\" -maxdepth 5 -type d "
            "\\( -path '*/sensor/train' -o -path '*/train' \\) -print | head -20",
            "export DWC_AV2_ROOT=<standard-av2-root-with-sensor-train-val-test>",
            "python3 -m starVLA.tools.audit_official_blockers "
            "--av2-root \"$DWC_AV2_ROOT\" --py123d-python \"$PY123D_PYTHON\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_blockers_latest.json\"",
        ),
        expected_artifacts=("$DWC_AV2_ROOT with sensor/train, sensor/val, or equivalent split dirs",),
        done_check=(
            "official blocker gate av2_standard_sensor_root is ready",
            "next py123d export can produce canonical Argoverse 2 windows",
        ),
    ),
    RemediationTemplate(
        step_id="P2-kitti360-standard-root",
        gate_id="kitti360_standard_raw_root",
        phase="data",
        title="Locate or extract standard KITTI-360 raw directories.",
        blocker_prefixes=(
            "missing_kitti360_root",
            "missing_kitti360_standard_dir",
            "non_standard_kitti360_fallback_data_dir",
        ),
        commands=(
            "find \"$DWC_KITTI360_SEARCH_ROOT\" -maxdepth 5 -type d "
            "\\( -name data_2d_raw -o -name data_3d_raw -o -name data_poses -o -name calibration \\) -print",
            "export DWC_KITTI360_ROOT=<standard-kitti360-root>",
            "python3 -m starVLA.tools.audit_official_blockers "
            "--kitti360-root \"$DWC_KITTI360_ROOT\" --py123d-python \"$PY123D_PYTHON\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_blockers_latest.json\"",
        ),
        expected_artifacts=("$DWC_KITTI360_ROOT with data_2d_raw, data_3d_raw, data_poses, and calibration",),
        done_check=(
            "official blocker gate kitti360_standard_raw_root is ready",
            "fallback data-only root is not used for py123d/KITTI-360 trainability claims",
        ),
    ),
    RemediationTemplate(
        step_id="P2-py123d-runtime",
        gate_id="p2_py123d_runtime",
        phase="runtime",
        title="Provide a py123d conversion runtime outside the training process.",
        blocker_prefixes=("missing_py123d_conversion_environment",),
        commands=(
            "\"$PY123D_PYTHON\" - <<'PY'\nimport py123d\nprint('py123d', getattr(py123d, '__version__', 'unknown'))\nPY",
            "python3 -m starVLA.tools.audit_official_blockers "
            "--av2-root \"$DWC_AV2_ROOT\" --kitti360-root \"$DWC_KITTI360_ROOT\" "
            "--py123d-python \"$PY123D_PYTHON\" "
            "--output-json \"$STARVLA_DWC_WORKDIR/official_blockers_latest.json\"",
        ),
        expected_artifacts=("$PY123D_PYTHON import proof", "$STARVLA_DWC_WORKDIR/official_blockers_latest.json"),
        done_check=("P2 blocker gates no longer contain missing_py123d_conversion_environment",),
    ),
)


def build_official_remediation_plan(official_blockers: Mapping[str, Any]) -> dict[str, Any]:
    """Return an ordered remediation queue for a blocker preflight payload."""

    gates = [gate for gate in official_blockers.get("gates", ()) if isinstance(gate, Mapping)]
    ready_gates = [dict(gate) for gate in gates if gate.get("status") == "ready"]
    steps = _dedupe_steps(
        _step_from_template(template, gate)
        for gate in gates
        for template in TEMPLATES
        if _template_matches_gate(template, gate)
    )
    steps = sorted(steps, key=lambda step: (PHASE_ORDER.get(step["phase"], 99), step["step_id"]))
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "input_gates": len(gates),
            "ready_gates": len(ready_gates),
            "blocked_gates": sum(gate.get("status") not in {"ready", "metric_pending"} for gate in gates),
            "remediation_steps": len(steps),
            "data_steps": sum(step["phase"] == "data" for step in steps),
            "runtime_steps": sum(step["phase"] == "runtime" for step in steps),
            "artifact_steps": sum(step["phase"] == "artifact" for step in steps),
            "metric_steps": sum(step["phase"] == "metric" for step in steps),
        },
        "ready_gates": ready_gates,
        "steps": steps,
        "claim_boundary": (
            "These steps unblock official benchmark comparability. They do not promote a framework "
            "to faithful SOTA reproduction unless the reproduction plan claim_level is updated and "
            "the benchmark artifact belongs to that checkpoint/config."
        ),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the remediation queue as Markdown."""

    summary = report["summary"]
    lines = [
        "# StarVLA-Drive Official Remediation Plan",
        "",
        f"- Input gates: {summary['input_gates']}",
        f"- Ready gates: {summary['ready_gates']}",
        f"- Remediation steps: {summary['remediation_steps']}",
        "",
        "| Step | Gate | Dataset | Phase | Affected Frameworks | Blockers |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for step in report["steps"]:
        lines.append(
            "| "
            f"`{_escape(step['step_id'])}` | "
            f"`{_escape(step['gate_id'])}` | "
            f"{_escape(step['dataset'])} | "
            f"`{_escape(step['phase'])}` | "
            f"{_inline_code_list(step['affected_frameworks'])} | "
            f"{_inline_code_list(step['matched_blockers'])} |"
        )
    lines.extend(("", "## Commands", ""))
    for step in report["steps"]:
        lines.extend(
            (
                f"### `{step['step_id']}`",
                "",
                str(step["title"]),
                "",
                "```bash",
                "\n".join(str(command) for command in step["commands"]),
                "```",
                "",
                "Done check:",
                _bullet_lines(step["done_check"]),
                "",
            )
        )
    lines.extend(("## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines)


def write_official_remediation_plan(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write remediation JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(report) + "\n", encoding="utf-8")


def _step_from_template(template: RemediationTemplate, gate: Mapping[str, Any]) -> dict[str, Any]:
    matched = _matched_blockers(template, gate)
    dataset = str(gate.get("dataset", ""))
    return {
        "step_id": template.step_id,
        "gate_id": template.gate_id,
        "dataset": dataset,
        "phase": template.phase,
        "title": template.title,
        "gate_status": str(gate.get("status", "unknown")),
        "matched_blockers": matched,
        "affected_frameworks": _affected_frameworks(dataset),
        "commands": list(template.commands),
        "expected_artifacts": list(template.expected_artifacts),
        "done_check": list(template.done_check),
    }


def _template_matches_gate(template: RemediationTemplate, gate: Mapping[str, Any]) -> bool:
    return template.gate_id == gate.get("gate_id") and bool(_matched_blockers(template, gate))


def _matched_blockers(template: RemediationTemplate, gate: Mapping[str, Any]) -> list[str]:
    blockers = [str(blocker) for blocker in gate.get("blockers", ()) if blocker]
    return [
        blocker
        for blocker in blockers
        if any(blocker.startswith(prefix) for prefix in template.blocker_prefixes)
    ]


def _affected_frameworks(dataset: str) -> list[str]:
    return [entry.framework_name for entry in REPRODUCTION_PLAN if entry.dataset == dataset]


def _dedupe_steps(steps: Sequence[dict[str, Any]] | Any) -> list[dict[str, Any]]:
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for step in steps:
        step_id = str(step["step_id"])
        if step_id in seen:
            continue
        seen.add(step_id)
        output.append(step)
    return output


def _inline_code_list(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _bullet_lines(values: object) -> str:
    if not isinstance(values, list) or not values:
        return "- none"
    return "\n".join(f"- {value}" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def _load_json(path: str | Path) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"official blockers artifact must be a JSON object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export an official benchmark remediation plan.")
    parser.add_argument("--official-blockers", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_official_remediation_plan(_load_json(args.official_blockers))
    write_official_remediation_plan(report, output_json=args.output_json, output_md=args.output_md)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
