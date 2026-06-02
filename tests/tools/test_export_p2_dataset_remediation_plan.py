import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.export_p2_dataset_remediation_plan import (
    FORMAT_VERSION,
    build_p2_dataset_remediation_plan,
    main,
    render_markdown_plan,
)


class ExportP2DatasetRemediationPlanTest(unittest.TestCase):
    def test_nonstandard_candidates_generate_blocked_rows_and_probe_commands(self) -> None:
        payload = build_p2_dataset_remediation_plan(_dwc_audit_payload())
        rows = {row["slug"]: row for row in payload["rows"]}

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["summary"]["datasets"], 2)
        self.assertEqual(payload["summary"]["blocked"], 2)
        self.assertEqual(payload["summary"]["blocked_by_candidate_summary"], 2)
        self.assertEqual(payload["summary"]["pretraining_only_candidates"], 2)
        self.assertEqual(payload["rows"], payload["dataset_rows"])
        self.assertEqual(rows["argoverse2"]["status"], "blocked_non_standard_candidates")
        self.assertEqual(rows["kitti360"]["status"], "blocked_non_standard_candidates")
        self.assertEqual(
            rows["argoverse2"]["audit_blocked_reason"],
            "only_pretraining_or_nonstandard_candidates_found",
        )
        self.assertEqual(rows["argoverse2"]["audit_candidate_count"], 1)
        self.assertFalse(rows["argoverse2"]["audit_standard_root_found"])
        self.assertEqual(rows["argoverse2"]["audit_trajectory_action_ready_candidates"], 0)
        self.assertEqual(rows["argoverse2"]["pretraining_only_candidate_count"], 1)
        self.assertEqual(rows["kitti360"]["pretraining_only_candidate_count"], 1)
        self.assertIn(
            "candidate_summary_blocked_reason:only_pretraining_or_nonstandard_candidates_found",
            rows["argoverse2"]["blockers"],
        )
        self.assertIn("no_standard_candidate:argoverse2", rows["argoverse2"]["blockers"])
        self.assertIn("missing_av2_standard_sensor_split", rows["argoverse2"]["blockers"])
        self.assertIn("trajectory_action_labels_missing", rows["argoverse2"]["blockers"])
        self.assertIn("non_standard_kitti360_fallback_data_dir", rows["kitti360"]["blockers"])
        self.assertIn("pointcloud_segmentation_pretraining", rows["kitti360"]["candidate_kinds"])
        self.assertIn("probe_archive", " ".join(rows["argoverse2"]["commands"]))
        self.assertIn("build_py123d_manifest", " ".join(rows["argoverse2"]["commands"]))
        self.assertIn("build_p2_pretraining_manifest", " ".join(rows["argoverse2"]["commands"]))
        self.assertIn("DrivingPretrainingSmoke", " ".join(rows["kitti360"]["commands"]))
        self.assertIn("build_manifest_from_records", " ".join(rows["kitti360"]["commands"]))
        self.assertTrue(rows["argoverse2"]["commands"][-1].startswith("# Do not run conversion"))

    def test_public_safe_plan_redacts_private_candidate_paths(self) -> None:
        payload = build_p2_dataset_remediation_plan(_dwc_audit_payload(), public_safe=True)
        rows = {row["slug"]: row for row in payload["rows"]}
        markdown = render_markdown_plan(payload)
        encoded = json.dumps(payload, sort_keys=True)

        self.assertNotIn("/mnt/", encoded)
        self.assertNotIn("/mnt/", markdown)
        self.assertEqual(rows["argoverse2"]["candidates"][0]["path"], "<argoverse2-candidate-1>")
        self.assertEqual(rows["kitti360"]["candidates"][0]["path"], "<kitti360-candidate-1>")
        self.assertTrue(rows["argoverse2"]["candidates"][0]["path_redacted"])
        self.assertTrue(rows["kitti360"]["candidates"][0]["path_redacted"])
        self.assertIn("build_p2_pretraining_manifest", " ".join(rows["argoverse2"]["commands"]))
        self.assertIn("${DWC_AV2_PRETRAINING_CANDIDATE_ROOT}", " ".join(rows["argoverse2"]["commands"]))
        self.assertIn("${DWC_KITTI360_PRETRAINING_CANDIDATE_ROOT}", " ".join(rows["kitti360"]["commands"]))

    def test_standard_candidate_is_reported_without_nonstandard_blocker(self) -> None:
        audit = _dwc_audit_payload()
        audit["gates"]["p2_py123d"]["candidate_roots"]["argoverse2"] = [
            {
                "path": "/mnt/dwc/av2_sensor",
                "status": "standard_root",
                "issues": [],
                "sample_entries": ["sensor"],
            }
        ]

        payload = build_p2_dataset_remediation_plan(audit)
        argoverse = next(row for row in payload["rows"] if row["slug"] == "argoverse2")

        self.assertEqual(argoverse["status"], "standard_candidate_found")
        self.assertEqual(argoverse["standard_candidate_count"], 1)
        self.assertNotIn("no_standard_candidate:argoverse2", argoverse["blockers"])
        self.assertNotIn("Do not run conversion", " ".join(argoverse["commands"]))

    def test_markdown_and_cli_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            audit_path = root / "dwc_audit.json"
            output_json = root / "p2_remediation.json"
            output_md = root / "p2_remediation.md"
            audit_path.write_text(json.dumps(_dwc_audit_payload()), encoding="utf-8")

            exit_code = main(
                [
                    "--dwc-audit",
                    str(audit_path),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertIn("Argoverse 2", markdown)
        self.assertIn("KITTI-360", markdown)
        self.assertIn("Audit Reason", markdown)
        self.assertIn("only_pretraining_or_nonstandard_candidates_found", markdown)
        self.assertEqual(render_markdown_plan(payload) + "\n", markdown)


def _dwc_audit_payload() -> dict[str, object]:
    return {
        "gates": {
            "p2_py123d": {
                "ready_datasets": ["nuplan", "pandaset"],
                "missing_datasets": ["argoverse2", "kitti360"],
                "candidate_roots": {
                    "argoverse2": [
                        {
                            "path": "/mnt/public/argoverse",
                            "status": "candidate_non_standard",
                            "candidate_kind": "vqa_image_archive",
                            "trainability_scope": "pretraining_only",
                            "issues": ["missing_av2_standard_sensor_split", "trajectory_action_labels_missing"],
                            "sample_entries": ["argoverse_train_shard_0000.tar"],
                        }
                    ],
                    "kitti360": [
                        {
                            "path": "/mnt/public/kitti360_sample",
                            "status": "candidate_non_standard",
                            "candidate_kind": "pointcloud_segmentation_pretraining",
                            "trainability_scope": "pretraining_only",
                            "issues": [
                                "missing_kitti360_standard_dir:data_2d_raw",
                                "non_standard_kitti360_fallback_data_dir",
                                "trajectory_action_labels_missing",
                            ],
                            "sample_entries": ["data"],
                        }
                    ],
                },
                "candidate_summary": {
                    "argoverse2": {
                        "candidate_count": 1,
                        "standard_root_found": False,
                        "trajectory_action_ready_candidates": 0,
                        "pretraining_only_candidates": 1,
                        "non_standard_candidates": 1,
                        "candidate_kinds": ["vqa_image_archive"],
                        "blocked_reason": "only_pretraining_or_nonstandard_candidates_found",
                    },
                    "kitti360": {
                        "candidate_count": 1,
                        "standard_root_found": False,
                        "trajectory_action_ready_candidates": 0,
                        "pretraining_only_candidates": 1,
                        "non_standard_candidates": 1,
                        "candidate_kinds": ["pointcloud_segmentation_pretraining"],
                        "blocked_reason": "only_pretraining_or_nonstandard_candidates_found",
                    },
                },
            }
        }
    }


if __name__ == "__main__":
    unittest.main()
