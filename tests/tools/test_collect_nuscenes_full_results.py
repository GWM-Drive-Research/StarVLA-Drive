import json
import tempfile
import unittest
from pathlib import Path

from starVLA.formal_training_plan import FORMAL_TRAINING_PLAN
from starVLA.tools.collect_nuscenes_full_results import (
    FORMAT_VERSION,
    collect_nuscenes_full_results,
    main,
    render_nuscenes_full_results_markdown,
)


class CollectNuScenesFullResultsTest(unittest.TestCase):
    def test_collects_present_metrics_and_keeps_missing_runs_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            run_id = "starvla_nusc_opendrive_full_rtest"
            metric_path = root / run_id / "nuscenes_val_planning_metrics.json"
            metric_path.parent.mkdir(parents=True)
            metric_path.write_text(
                json.dumps(
                    {
                        "benchmark": "nuscenes",
                        "framework": "OpenDriveVLACompat",
                        "l2_1s": 0.5,
                        "l2_2s": 1.0,
                        "l2_3s": 1.5,
                        "l2_avg": 1.0,
                        "metric_scope": "starvla_open_loop_model",
                        "records": 42,
                        "run_id": "config_run_id",
                        "collision_available": True,
                        "collision_rate_avg": 0.125,
                        "l2_gate": {"passed": True, "status": "pass"},
                    }
                ),
                encoding="utf-8",
            )

            report = collect_nuscenes_full_results(run_root=root, run_suffix="rtest")

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["summary"]["expected_runs"], len(FORMAL_TRAINING_PLAN))
        self.assertEqual(report["summary"]["metrics_found"], 1)
        self.assertEqual(report["summary"]["pending_runs"], 2)
        self.assertEqual(report["summary"]["best_framework"], "OpenDriveVLACompat")
        rows = {row["framework"]: row for row in report["rows"]}
        self.assertEqual(rows["OpenDriveVLACompat"]["status"], "pass")
        self.assertEqual(rows["OpenDriveVLACompat"]["metrics"]["run_id"], run_id)
        self.assertEqual(rows["OpenDriveVLACompat"]["metrics"]["config_run_id"], "config_run_id")
        self.assertEqual(rows["FSDriveCompat"]["status"], "pending")
        self.assertEqual(
            report["paper_alignment"]["planning_l2_1s_2s_3s_avg"],
            "covered_by_nuscenes_val_planning_metrics",
        )
        self.assertEqual(
            report["paper_alignment"]["collision_rate"],
            "partially_covered_by_future_agent_bev_collision_rate",
        )
        self.assertIn("not official nuScenes collision", report["claim_boundary"])

    def test_markdown_and_cli_write_report_and_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "report.json"
            output_md = root / "report.md"
            leaderboard_json = root / "leaderboard.json"

            exit_code = main(
                [
                    "--run-root",
                    str(root),
                    "--run-suffix",
                    "rtest",
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                    "--output-leaderboard-json",
                    str(leaderboard_json),
                ]
            )
            report = json.loads(output_json.read_text(encoding="utf-8"))
            leaderboard = json.loads(leaderboard_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(report["summary"]["metrics_found"], 0)
        self.assertEqual(len(leaderboard), len(FORMAL_TRAINING_PLAN))
        self.assertIn("# StarVLA nuScenes Full Results", markdown)
        self.assertIn("Pending runs: 3", markdown)
        self.assertIn("Collision rate: unavailable_without_future_agent_occupancy", markdown)
        self.assertIn("Claim Boundary", render_nuscenes_full_results_markdown(report))

    def test_collect_marks_metrics_failed_when_l2_gate_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            run_id = "starvla_nusc_opendrive_full_rtest"
            metric_path = root / run_id / "nuscenes_val_planning_metrics.json"
            metric_path.parent.mkdir(parents=True)
            metric_path.write_text(
                json.dumps(
                    {
                        "benchmark": "nuscenes",
                        "framework": "OpenDriveVLACompat",
                        "l2_1s": 3.0,
                        "l2_2s": 6.0,
                        "l2_3s": 9.0,
                        "l2_avg": 6.0,
                        "records": 42,
                        "l2_gate": {
                            "passed": False,
                            "status": "fail",
                            "baseline_name": "train_timestep_mean",
                            "relative_improvement_vs_timestep_mean": 0.02,
                            "required_relative_improvement": 0.05,
                        },
                    }
                ),
                encoding="utf-8",
            )

            report = collect_nuscenes_full_results(run_root=root, run_suffix="rtest")

        rows = {row["framework"]: row for row in report["rows"]}
        self.assertEqual(rows["OpenDriveVLACompat"]["status"], "fail")
        self.assertEqual(report["summary"]["metrics_found"], 0)
        self.assertEqual(report["summary"]["failed_runs"], 1)
        self.assertIn("failed_l2_gate", report["paper_alignment"]["planning_l2_1s_2s_3s_avg"])


if __name__ == "__main__":
    unittest.main()
