import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.audit_training_eval_coverage import (
    FORMAT_VERSION,
    build_training_eval_coverage,
    main,
    render_markdown_report,
)


class AuditTrainingEvalCoverageTest(unittest.TestCase):
    def test_report_flags_missing_planned_frameworks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(
                    _trainability_payload(
                        (
                            ("NAVSIM/OpenScene", "DrivingPDMPlanner"),
                            ("nuScenes mini", "QwenDrivingTrajectory"),
                        )
                    )
                ),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(trainability_artifacts=(trainability_path,))

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["overall_status"], "trainability_incomplete")
        self.assertEqual(report["summary"]["planned_reproduction_frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(report["summary"]["trainable_reproduction_frameworks"], 2)
        self.assertIn("DiffusionLTFPlanner", report["summary"]["missing_reproduction_frameworks"])
        navsim = _dataset(report, "NAVSIM/OpenScene")
        self.assertEqual(navsim["trainability_status"], "missing_planned_frameworks")
        self.assertIn("DrivingPDMPlanner", navsim["passing_frameworks"])

    def test_report_passes_trainability_but_keeps_official_metrics_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )
            official_path = Path(tmp_dir) / "official_gates.json"
            official_path.write_text(
                json.dumps(
                    {
                        "summary": {
                            "total": 4,
                            "official_ready": 0,
                            "official_pending": 4,
                            "invalid_artifacts": 1,
                        },
                        "gates": [
                            {
                                "benchmark": "navsim",
                                "dataset": "NAVSIM/OpenScene",
                                "status": "official_artifact_invalid",
                                "official_claim_ready": False,
                                "metric_scope": "official_navsim",
                                "primary_metric_name": "pdms",
                                "primary_metric": None,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(
                trainability_artifacts=(trainability_path,),
                official_gates_artifact=official_path,
            )

        self.assertEqual(report["overall_status"], "trainability_passed_official_metrics_pending")
        self.assertEqual(report["summary"]["trainable_reproduction_frameworks"], len(REPRODUCTION_PLAN))
        self.assertEqual(report["summary"]["missing_reproduction_frameworks"], [])
        self.assertEqual(report["official_metrics"]["summary"]["official_ready"], 0)
        self.assertEqual(report["official_metrics"]["summary"]["invalid_artifacts"], 1)

    def test_required_real_scope_filters_public_fixture_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(
                trainability_artifacts=(trainability_path,),
                required_trainability_scope="real_or_private_scratch",
            )

        self.assertEqual(report["summary"]["required_trainability_scope"], "real_or_private_scratch")
        self.assertEqual(report["overall_status"], "trainability_incomplete")
        self.assertEqual(report["summary"]["trainable_reproduction_frameworks"], 0)
        self.assertEqual(
            set(report["summary"]["missing_reproduction_frameworks"]),
            {entry.framework_name for entry in REPRODUCTION_PLAN},
        )

    def test_required_real_scope_accepts_scratch_manifest_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(
                    _trainability_payload(
                        ((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN),
                        manifest_prefix="/remote/workspace/starvla-dwc",
                    )
                ),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(
                trainability_artifacts=(trainability_path,),
                required_trainability_scope="real_or_private_scratch",
            )

        self.assertEqual(report["overall_status"], "trainability_passed_official_metrics_pending")
        self.assertEqual(report["summary"]["missing_reproduction_frameworks"], [])
        self.assertEqual(report["frameworks"][0]["trainability_status"], "passed")

    def test_trainability_input_can_be_previous_coverage_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            trainability_path.write_text(
                json.dumps(
                    _trainability_payload(
                        ((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN),
                        manifest_prefix="/remote/workspace/starvla-dwc",
                    )
                ),
                encoding="utf-8",
            )
            coverage_path = root / "previous_coverage.json"
            coverage_path.write_text(
                json.dumps(
                    {
                        "format": FORMAT_VERSION,
                        "summary": {
                            "trainability_artifacts": [str(trainability_path.name)],
                        },
                    }
                ),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(
                trainability_artifacts=(coverage_path,),
                required_trainability_scope="real_or_private_scratch",
            )

        self.assertEqual(report["overall_status"], "trainability_passed_official_metrics_pending")
        self.assertEqual(report["summary"]["trainability_rows"], len(REPRODUCTION_PLAN))
        self.assertEqual(report["summary"]["missing_reproduction_frameworks"], [])

    def test_trainability_input_can_be_latest_public_source_gate_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            gate_path = Path(tmp_dir) / "latest_public_source_gate.json"
            gate_path.write_text(
                json.dumps(
                    {
                        "format": "starvla_latest_public_source_dwc_gate_v1",
                        "trainability_artifact": _trainability_payload(
                            (("NAVSIM/OpenScene", "UniWorldVLACompat"),),
                            manifest_prefix="/remote/workspace/starvla-dwc",
                        ),
                    }
                ),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(
                trainability_artifacts=(gate_path,),
                required_trainability_scope="real_or_private_scratch",
            )

        self.assertEqual(report["summary"]["trainability_rows"], 1)
        self.assertEqual(_observed_framework(report, "UniWorldVLACompat")["trainability_status"], "passed")

    def test_required_real_scope_rejects_rows_without_manifest_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            payload = _trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)
            for row in payload["rows"]:
                del row["manifest_path"]
            trainability_path.write_text(json.dumps(payload), encoding="utf-8")

            report = build_training_eval_coverage(
                trainability_artifacts=(trainability_path,),
                required_trainability_scope="real_or_private_scratch",
            )

        self.assertEqual(report["overall_status"], "trainability_incomplete")
        self.assertEqual(report["summary"]["trainable_reproduction_frameworks"], 0)

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability_path = root / "trainability.json"
            output_json = root / "coverage.json"
            output_md = root / "coverage.md"
            trainability_path.write_text(
                json.dumps(_trainability_payload((entry.dataset, entry.framework_name) for entry in REPRODUCTION_PLAN)),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    "--trainability-artifact",
                    str(trainability_path),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["summary"]["missing_reproduction_frameworks"], [])
        self.assertIn("| Dataset | Trainability |", markdown)
        self.assertIn("official_metrics_pending", markdown)

    def test_p2_base_smoke_passes_without_planned_reproduction_frameworks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((("Argoverse 2", "DrivingTrajectorySmoke"),))),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(trainability_artifacts=(trainability_path,))

        argoverse = _dataset(report, "Argoverse 2")
        self.assertEqual(argoverse["trainability_status"], "base_smoke_passed")
        self.assertEqual(argoverse["missing_planned_frameworks"], [])

    def test_observed_trainability_frameworks_include_base_smoke_frameworks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability_path = Path(tmp_dir) / "trainability.json"
            trainability_path.write_text(
                json.dumps(_trainability_payload((("nuScenes mini", "DrivingTrajectorySmoke"),))),
                encoding="utf-8",
            )

            report = build_training_eval_coverage(trainability_artifacts=(trainability_path,))

        observed = _observed_framework(report, "DrivingTrajectorySmoke")
        self.assertEqual(observed["trainability_status"], "passed")
        self.assertEqual(observed["passing_datasets"], ["nuScenes mini"])
        self.assertEqual(observed["passing_scopes"], ["public_fixture"])

    def test_markdown_lists_missing_frameworks(self) -> None:
        report = build_training_eval_coverage()
        markdown = render_markdown_report(report)

        self.assertIn("Missing planned frameworks", markdown)
        self.assertIn("DrivingPDMPlanner", markdown)


def _trainability_payload(rows: object, *, manifest_prefix: str = "examples") -> dict[str, object]:
    return {
        "format": "starvla_trainability_smoke_v1",
        "status": "pass",
        "rows": [
            {
                "dataset": dataset,
                "framework": framework,
                "device": "cpu",
                "finite": True,
                "backward_ok": True,
                "parameter_delta": 1e-4,
                "status": "pass",
                "manifest_path": f"{manifest_prefix}/{framework}/manifest.jsonl",
            }
            for dataset, framework in rows
        ],
    }


def _dataset(report: dict[str, object], name: str) -> dict[str, object]:
    datasets = report["datasets"]
    assert isinstance(datasets, list)
    for row in datasets:
        if isinstance(row, dict) and row["dataset"] == name:
            return row
    raise AssertionError(f"dataset not found: {name}")


def _observed_framework(report: dict[str, object], name: str) -> dict[str, object]:
    frameworks = report["observed_trainability_frameworks"]
    assert isinstance(frameworks, list)
    for row in frameworks:
        if isinstance(row, dict) and row["framework"] == name:
            return row
    raise AssertionError(f"observed framework not found: {name}")


if __name__ == "__main__":
    unittest.main()
