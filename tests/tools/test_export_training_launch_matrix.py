import json
import tempfile
import unittest
from pathlib import Path

from starVLA.dataset_plan import DATASET_PLAN, PRIVATE_GATED
from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.export_training_launch_matrix import (
    FORMAT_VERSION,
    build_training_launch_matrix,
    main,
    render_markdown_launch_matrix,
    render_training_launch_matrix,
)


class ExportTrainingLaunchMatrixTest(unittest.TestCase):
    def test_matrix_covers_every_public_dataset_and_algorithm(self) -> None:
        payload = build_training_launch_matrix()

        public_datasets = {entry.dataset for entry in DATASET_PLAN if entry.priority != PRIVATE_GATED}
        algorithm_frameworks = {entry.framework_name for entry in REPRODUCTION_PLAN}

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual({row["dataset"] for row in payload["dataset_rows"]}, public_datasets)
        self.assertEqual({row["framework"] for row in payload["algorithm_rows"]}, algorithm_frameworks)
        self.assertEqual(payload["summary"]["datasets"], 8)
        self.assertEqual(payload["summary"]["algorithm_rows"], len(REPRODUCTION_PLAN))
        self.assertEqual(payload["summary"]["formal_training_rows"], 3)
        self.assertEqual(payload["summary"]["ready_algorithm_rows"], len(REPRODUCTION_PLAN))
        self.assertEqual(payload["summary"]["missing_algorithm_rows"], [])
        self.assertEqual(payload["summary"]["dwc_trajectory_ready_datasets"], 6)
        self.assertEqual(payload["summary"]["dwc_trajectory_blocked_datasets"], 2)

    def test_dataset_rows_have_public_and_dwc_launch_commands_without_private_paths(self) -> None:
        payload = build_training_launch_matrix()

        for row in payload["dataset_rows"]:
            with self.subTest(dataset=row["dataset"]):
                self.assertTrue(Path(row["public_train_config"]).exists())
                self.assertIn("starVLA.training.train_starvla", row["public_train_command"])
                self.assertIn("starVLA.tools.run_trainability_smoke", row["public_trainability_command"])
                self.assertIn(row["trainability_case_id"], row["public_trainability_command"])
                self.assertIn(row["dwc_manifest_env"], row["dwc_trainability_command"])
                self.assertIn(row["dwc_window_root_env"], row["dwc_trainability_command"])
                self.assertNotIn("$$STARVLA", row["dwc_trainability_command"])
                self.assertNotIn("/mnt/", row["public_train_command"])
                self.assertNotIn("/mnt/", row["dwc_trainability_command"])

    def test_p2_dataset_rows_use_include_p2_gate(self) -> None:
        payload = build_training_launch_matrix()
        rows = {row["dataset"]: row for row in payload["dataset_rows"]}

        self.assertIn("--include-p2", rows["Argoverse 2"]["dwc_trainability_command"])
        self.assertIn("--include-p2", rows["KITTI-360"]["dwc_trainability_command"])
        self.assertNotIn("--include-p2", rows["NAVSIM/OpenScene"]["dwc_trainability_command"])
        self.assertEqual(rows["Argoverse 2"]["dwc_trajectory_gate_status"], "blocked_standard_sensor_root_missing")
        self.assertEqual(rows["KITTI-360"]["dwc_trajectory_gate_status"], "blocked_standard_raw_root_missing")
        self.assertEqual(rows["nuPlan"]["dwc_trajectory_gate_status"], "passed")
        self.assertEqual(rows["PandaSet"]["dwc_trajectory_gate_status"], "base_smoke_passed")

    def test_algorithm_rows_bind_framework_to_config_dataset_and_metric_gate(self) -> None:
        payload = build_training_launch_matrix()
        rows = {row["framework"]: row for row in payload["algorithm_rows"]}

        diffusion = rows["DiffusionLTFPlanner"]
        unidrive = rows["UniDriveVLACompat"]

        self.assertEqual(diffusion["dataset"], "Waymo E2E/WOD-E2E")
        self.assertEqual(diffusion["trainability_case_id"], "waymo_e2e_fixture")
        self.assertIn("--framework DiffusionLTFPlanner", diffusion["dwc_trainability_command"])
        self.assertIn("Waymo RFS", diffusion["metric_gate"])
        self.assertEqual(unidrive["dataset"], "Bench2Drive")
        self.assertIn("Bench2Drive closed-loop", unidrive["metric_gate"])
        for row in payload["algorithm_rows"]:
            with self.subTest(framework=row["framework"]):
                self.assertTrue(Path(row["public_train_config"]).exists())
                self.assertEqual(row["status"], "ready")

    def test_formal_full_training_rows_are_public_safe_and_eval_bound(self) -> None:
        payload = build_training_launch_matrix()
        rows = {row["framework"]: row for row in payload["formal_training_rows"]}

        self.assertEqual(set(rows), {"OpenDriveVLACompat", "FSDriveCompat", "ColaVLACompat"})
        for row in rows.values():
            with self.subTest(framework=row["framework"]):
                self.assertTrue(Path(row["config"]).exists())
                self.assertEqual(row["dataset"], "nuScenes full trainval")
                self.assertEqual(row["max_train_steps"], 50000)
                self.assertIn("accelerate launch", row["train_command"])
                self.assertIn("--run_id=", row["train_command"])
                self.assertIn("--datasets.vla_data.manifest_path", row["train_command"])
                self.assertIn("--trainer.max_train_steps=50000", row["train_command"])
                self.assertNotIn(" datasets.vla_data.manifest_path=", row["train_command"])
                self.assertIn("starVLA.eval.nuscenes_planning_eval", row["eval_command"])
                self.assertIn(row["train_manifest_env"], row["train_command"])
                self.assertIn(row["val_manifest_env"], row["eval_command"])
                self.assertNotIn("/mnt/", row["train_command"])
                self.assertNotIn("/mnt/", row["eval_command"])
                self.assertIn("L2", row["metric_scope"])

    def test_evaluation_rows_define_unified_horizontal_surface(self) -> None:
        payload = build_training_launch_matrix()
        rows = {row["dataset"]: row for row in payload["evaluation_rows"]}

        self.assertIn("STARVLA_NAVSIM_METRICS_ARTIFACT", rows["NAVSIM/OpenScene"]["official_artifact_envs"])
        self.assertIn("STARVLA_WAYMO_RFS_ARTIFACT", rows["Waymo E2E/WOD-E2E"]["official_artifact_envs"])
        self.assertIn(
            "STARVLA_BENCH2DRIVE_CONTROL_EXPORT",
            rows["Bench2Drive"]["official_artifact_envs"],
        )
        self.assertEqual(rows["PandaSet"]["official_artifact_envs"], [])
        self.assertIn("audit_dwc_sota_readiness", rows["NAVSIM/OpenScene"]["readiness_command"])
        self.assertIn("unified_leaderboard", rows["NAVSIM/OpenScene"]["comparison_surface"])
        self.assertNotIn("$$STARVLA", payload["global_commands"]["dwc_all_trainability"])
        self.assertIn("all_ready_real_dwc.json", payload["global_commands"]["dwc_all_trainability"])
        self.assertIn("--case nuplan_fixture", payload["global_commands"]["dwc_all_trainability"])
        self.assertIn("--case pandaset_fixture", payload["global_commands"]["dwc_all_trainability"])
        self.assertNotIn("$STARVLA_DWC_ARGOVERSE2_MANIFEST", payload["global_commands"]["dwc_all_trainability"])
        self.assertNotIn("$STARVLA_DWC_KITTI360_MANIFEST", payload["global_commands"]["dwc_all_trainability"])

    def test_markdown_and_render_helpers(self) -> None:
        payload = build_training_launch_matrix()
        markdown = render_markdown_launch_matrix(payload)

        self.assertIn("# StarVLA-Drive Training Launch Matrix", markdown)
        self.assertIn("NAVSIM/OpenScene", markdown)
        self.assertIn("Waymo E2E/WOD-E2E", markdown)
        self.assertIn("Bench2Drive", markdown)
        self.assertIn("Argoverse 2", markdown)
        self.assertIn("KITTI-360", markdown)
        self.assertIn("Unified Horizontal Evaluation", markdown)
        self.assertIn("Formal Full-Training Rows", markdown)
        self.assertIn("Claim Boundary", markdown)
        rendered_json = render_training_launch_matrix(output_format="json")
        self.assertIn('"format": "starvla_training_launch_matrix_v1"', rendered_json)
        with self.assertRaises(ValueError):
            render_training_launch_matrix(output_format="yaml")

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "launch_matrix.json"
            output_md = root / "launch_matrix.md"

            exit_code = main(["--output-json", str(output_json), "--output-md", str(output_md)])
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertIn("DiffusionLTFPlanner", markdown)
        self.assertIn("horizontal_readiness", payload["global_commands"])
        self.assertIn("collect_nuscenes_full_results", payload["global_commands"]["nuscenes_full_results"])
        self.assertNotIn("/mnt/", payload["global_commands"]["nuscenes_full_results"])

    def test_static_training_launch_matrix_doc_is_synced(self) -> None:
        expected = render_markdown_launch_matrix(build_training_launch_matrix()) + "\n"
        actual = Path("docs/starvla_drive_training_launch_matrix.md").read_text(encoding="utf-8")

        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
