import json
import tempfile
import unittest
from pathlib import Path

from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates
from starVLA.eval.unified_leaderboard import (
    UnifiedEvalRecord,
    build_unified_eval_board,
    collect_fixture_smoke_eval_board,
    main,
    pending_nuscenes_planning_record,
    record_from_bench2drive_validation,
    record_from_navsim_metrics,
    record_from_nuscenes_planning_metrics,
    record_from_official_benchmark_gate,
    write_unified_eval_board,
)
from starVLA.reproduction_plan import OFFICIAL_REPRODUCTION, SMOKE_OR_COMPATIBILITY


class UnifiedEvalLeaderboardTest(unittest.TestCase):
    def test_records_normalize_dataset_specific_metrics(self) -> None:
        navsim = record_from_navsim_metrics(
            {"benchmark": "navsim", "metric_scope": "fixture_open_loop_proxy", "records": 1, "fde": 0.0},
            artifact_path="navsim_metrics.json",
        )
        bench2drive = record_from_bench2drive_validation(
            {"benchmark": "bench2drive", "metric_scope": "fixture_action_schema", "records": 1, "ok": True},
            artifact_path="bench2drive_schema.json",
        )

        self.assertEqual(navsim.dataset, "NAVSIM/OpenScene")
        self.assertEqual(navsim.framework, "DrivingPDMPlanner")
        self.assertEqual(navsim.primary_metric_name, "fde")
        self.assertFalse(navsim.higher_is_better)
        self.assertEqual(bench2drive.primary_metric_name, "schema_valid")
        self.assertTrue(bench2drive.higher_is_better)
        self.assertEqual(bench2drive.primary_metric, 1.0)

    def test_board_is_stable_and_serializable(self) -> None:
        records = (
            UnifiedEvalRecord(
                dataset="Bench2Drive",
                benchmark="bench2drive",
                algorithm="UniDriveVLA compatibility",
                framework="UniDriveVLACompat",
                metric_scope="fixture_action_schema",
                claim_level="smoke_or_compatibility",
                status="pass",
                records=1,
                primary_metric_name="schema_valid",
                primary_metric=1.0,
                higher_is_better=True,
                metrics={"ok": True},
            ),
            UnifiedEvalRecord(
                dataset="NAVSIM/OpenScene",
                benchmark="navsim",
                algorithm="PDM-style baseline",
                framework="DrivingPDMPlanner",
                metric_scope="fixture_open_loop_proxy",
                claim_level="smoke_or_compatibility",
                status="pass",
                records=1,
                primary_metric_name="fde",
                primary_metric=0.0,
                higher_is_better=False,
                metrics={"fde": 0.0},
            ),
        )

        board = build_unified_eval_board(records)

        self.assertEqual([row["benchmark"] for row in board], ["navsim", "bench2drive"])
        self.assertEqual(board[0]["primary_metric"], 0.0)
        self.assertEqual(board[1]["direction"], "higher")

    def test_writer_outputs_json_and_markdown(self) -> None:
        record = UnifiedEvalRecord(
            dataset="NAVSIM/OpenScene",
            benchmark="navsim",
            algorithm="PDM-style baseline",
            framework="DrivingPDMPlanner",
            metric_scope="fixture_open_loop_proxy",
            claim_level="smoke_or_compatibility",
            status="pass",
            records=1,
            primary_metric_name="fde",
            primary_metric=0.0,
            higher_is_better=False,
            metrics={"fde": 0.0},
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_json = Path(tmp_dir) / "leaderboard.json"
            output_md = Path(tmp_dir) / "leaderboard.md"

            write_unified_eval_board((record,), output_json=output_json, output_md=output_md)
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            table = output_md.read_text(encoding="utf-8")

        self.assertEqual(payload[0]["framework"], "DrivingPDMPlanner")
        self.assertIn("| Dataset | Benchmark | Framework |", table)
        self.assertIn("NAVSIM/OpenScene", table)

    def test_collect_fixture_smoke_eval_board_runs_all_current_p0_p1_surfaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            records = collect_fixture_smoke_eval_board(Path(tmp_dir))

        self.assertEqual([record.benchmark for record in records], ["navsim", "nuscenes", "waymo_e2e", "bench2drive"])
        self.assertTrue(all(record.status == "pass" for record in records))
        self.assertTrue(all(record.records == 1 for record in records))

    def test_cli_writes_unified_smoke_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_json = Path(tmp_dir) / "board.json"
            output_md = Path(tmp_dir) / "board.md"

            exit_code = main(
                [
                    "--output-dir",
                    str(Path(tmp_dir) / "artifacts"),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(payload), 4)
        self.assertEqual(payload[2]["benchmark"], "waymo_e2e")

    def test_official_gate_can_be_appended_to_unified_board(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            navsim_metrics = Path(tmp_dir) / "navsim_metrics.json"
            navsim_metrics.write_text(json.dumps({"pdms": 91.3, "records": 128}), encoding="utf-8")
            gate = build_official_benchmark_gates(navsim_metrics_path=navsim_metrics)[0]

            record = record_from_official_benchmark_gate(gate)

        self.assertEqual(record.dataset, "NAVSIM/OpenScene")
        self.assertEqual(record.benchmark, "navsim")
        self.assertEqual(record.claim_level, OFFICIAL_REPRODUCTION)
        self.assertEqual(record.metric_scope, "official_navsim")
        self.assertEqual(record.primary_metric_name, "pdms")
        self.assertEqual(record.primary_metric, 91.3)
        self.assertEqual(record.status, "pass")

    def test_cli_option_appends_official_gate_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            navsim_metrics = root / "navsim_metrics.json"
            output_json = root / "board.json"
            output_md = root / "board.md"
            navsim_metrics.write_text(json.dumps({"pdms": 91.3, "records": 128}), encoding="utf-8")

            exit_code = main(
                [
                    "--output-dir",
                    str(root / "artifacts"),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                    "--include-official-gates",
                    "--navsim-metrics",
                    str(navsim_metrics),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(payload), 8)
        official_rows = [row for row in payload if row["metric_scope"] == "official_navsim"]
        self.assertEqual(len(official_rows), 1)
        self.assertEqual(official_rows[0]["claim_level"], OFFICIAL_REPRODUCTION)

    def test_cli_appends_navsim_score_artifact_without_promoting_official_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            navsim_score_artifact = root / "navsim_score_smoke_metrics.json"
            output_json = root / "board.json"
            output_md = root / "board.md"
            navsim_score_artifact.write_text(
                json.dumps(
                    {
                        "benchmark": "navsim",
                        "claim_scope": "smoke",
                        "max_scenes": 2,
                        "metric_scope": "official_navsim_smoke",
                        "records": 21,
                        "score_mean": 0.385219,
                    }
                ),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    "--output-dir",
                    str(root / "artifacts"),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                    "--navsim-score-artifact",
                    str(navsim_score_artifact),
                    "--include-official-gates",
                    "--navsim-metrics",
                    str(navsim_score_artifact),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(payload), 9)
        score_rows = [row for row in payload if row["metric_scope"] == "official_navsim_smoke"]
        official_rows = [row for row in payload if row["metric_scope"] == "official_navsim"]
        self.assertEqual(len(score_rows), 1)
        self.assertEqual(score_rows[0]["claim_level"], SMOKE_OR_COMPATIBILITY)
        self.assertEqual(score_rows[0]["primary_metric_name"], "score_mean")
        self.assertEqual(score_rows[0]["primary_metric"], 0.385219)
        self.assertEqual(score_rows[0]["status"], "pass")
        self.assertEqual(len(official_rows), 1)
        self.assertEqual(official_rows[0]["claim_level"], SMOKE_OR_COMPATIBILITY)
        self.assertEqual(official_rows[0]["status"], "fail")

    def test_cli_appends_nuscenes_planning_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            metrics_path = root / "nuscenes_planning_metrics.json"
            output_json = root / "board.json"
            output_md = root / "board.md"
            metrics_path.write_text(
                json.dumps(
                    {
                        "benchmark": "nuscenes",
                        "collision_available": True,
                        "collision_rate_avg": 0.0,
                        "framework": "OpenDriveVLACompat",
                        "l2_avg": 5.1,
                        "metric_scope": "starvla_open_loop_model",
                        "records": 8,
                    }
                ),
                encoding="utf-8",
            )

            exit_code = main(
                [
                    "--output-dir",
                    str(root / "artifacts"),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                    "--nuscenes-planning-artifact",
                    str(metrics_path),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        planning_rows = [
            row
            for row in payload
            if row["framework"] == "OpenDriveVLACompat"
            and row["metric_scope"] == "starvla_open_loop_model"
        ]
        self.assertEqual(len(planning_rows), 1)
        self.assertEqual(planning_rows[0]["primary_metric_name"], "l2_avg")
        self.assertEqual(planning_rows[0]["metrics"]["collision_rate_avg"], 0.0)

    def test_navsim_official_score_artifact_promotes_claim_level(self) -> None:
        record = record_from_navsim_metrics(
            {
                "benchmark": "navsim",
                "claim_scope": "official",
                "metric_scope": "official_navsim",
                "pdms": 0.21078653437905362,
                "pdms_source": "extended_pdm_score_combined",
                "records": 5915,
                "valid_scenario_records": 5912,
            },
            artifact_path="navsim_score_official_metrics.json",
        )

        self.assertEqual(record.claim_level, OFFICIAL_REPRODUCTION)
        self.assertEqual(record.metric_scope, "official_navsim")
        self.assertEqual(record.primary_metric_name, "pdms")
        self.assertEqual(record.primary_metric, 0.21078653437905362)
        self.assertEqual(record.status, "pass")

    def test_full_nuscenes_planning_metrics_use_l2_avg_as_primary(self) -> None:
        record = record_from_nuscenes_planning_metrics(
            {
                "benchmark": "nuscenes",
                "config_yaml": "examples/nuScenes/train_files/fsdrive_compat_full.yaml",
                "l2_1s": 0.4,
                "l2_2s": 0.9,
                "l2_3s": 1.5,
                "l2_avg": 0.933333,
                "metric_scope": "starvla_open_loop_model",
                "records": 6019,
            },
            artifact_path="runs/fsdrive/nuscenes_val_planning_metrics.json",
        )

        self.assertEqual(record.dataset, "nuScenes full trainval")
        self.assertEqual(record.framework, "FSDriveCompat")
        self.assertEqual(record.primary_metric_name, "l2_avg")
        self.assertEqual(record.primary_metric, 0.933333)
        self.assertFalse(record.higher_is_better)
        self.assertEqual(record.claim_level, SMOKE_OR_COMPATIBILITY)
        self.assertIn("not an official nuScenes collision", record.notes[0])

    def test_pending_full_nuscenes_row_keeps_missing_artifact_visible(self) -> None:
        record = pending_nuscenes_planning_record(
            framework="OpenDriveVLACompat",
            run_id="starvla_nusc_opendrive_full_test",
            artifact_path="runs/starvla_nusc_opendrive_full_test/nuscenes_val_planning_metrics.json",
        )

        self.assertEqual(record.status, "pending")
        self.assertEqual(record.records, 0)
        self.assertIsNone(record.primary_metric)
        self.assertEqual(record.metrics["artifact_missing"], True)


if __name__ == "__main__":
    unittest.main()
