import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.collect_onevl_reproduction_evidence import (
    FORMAT_VERSION,
    collect_exact_metric_evidence,
    collect_inference_run_evidence,
    collect_onevl_reproduction_evidence,
    collect_training_run_evidence,
    parse_exact_metric_progress,
)


class CollectOneVLReproductionEvidenceTest(unittest.TestCase):
    def test_parses_latest_exact_metric_progress(self) -> None:
        progress = parse_exact_metric_progress(
            "\rCompute PDM-Score:   1%| | 99/12145 [01:02<2:00:00, 1.0it/s]"
            "\rCompute PDM-Score:   4%| | 614/12145 [38:06<3:00:00, 1.0it/s]"
        )

        self.assertIsNotNone(progress)
        assert progress is not None
        self.assertEqual(progress["current"], 614)
        self.assertEqual(progress["total"], 12145)
        self.assertEqual(progress["elapsed"], "38:06")
        self.assertGreater(progress["fraction"], 0.05)

    def test_collects_complete_exact_metric_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "exact"
            score_dir = run_dir / "official_metrics"
            score_dir.mkdir(parents=True)
            (score_dir / "run_pdm_score_from_submission.log").write_text(
                "\rCompute PDM-Score: 100%| | 12145/12145 [2:00:00<00:00, 1.0it/s]",
                encoding="utf-8",
            )
            (score_dir / "onevl_navsim_exact.json").write_text(
                json.dumps(
                    {
                        "pdms": 0.77,
                        "pdms_source": "average",
                        "valid_scenario_records": 12145,
                        "artifact_origin": "starvla_official_run",
                        "starvla_promotable": True,
                    }
                ),
                encoding="utf-8",
            )
            (score_dir / "onevl_navsim_exact_manifest.json").write_text(
                json.dumps({"format": "starvla_onevl_navsim_exact_metric_manifest_v1"}),
                encoding="utf-8",
            )

            evidence = collect_exact_metric_evidence(run_dir)

        self.assertEqual(evidence["status"], "complete")
        self.assertTrue(evidence["metric_json"]["exists"])
        self.assertEqual(evidence["metric"]["valid_scenario_records"], 12145)
        self.assertEqual(evidence["progress"]["current"], 12145)

    def test_collects_stage2_checkpoint_and_latest_logging_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "stage2"
            checkpoint = run_dir / "training" / "stage2_e2e" / "v0" / "checkpoint-2"
            checkpoint.mkdir(parents=True)
            (run_dir / "onevl_train_stage_manifest.json").write_text(
                json.dumps({"format": "starvla_onevl_train_stage_manifest_v1", "checkpoint": str(checkpoint)}),
                encoding="utf-8",
            )
            log_dir = run_dir / "training" / "logs"
            log_dir.mkdir(parents=True)
            (log_dir / "stage2_e2e.log").write_text("stage2 ok\n", encoding="utf-8")
            (checkpoint.parent / "logging.jsonl").write_text(
                json.dumps({"global_step": 1, "loss": 1.2}) + "\n"
                + json.dumps({"global_step": 2, "loss": 0.8}) + "\n",
                encoding="utf-8",
            )

            evidence = collect_training_run_evidence("ms2", run_dir)

        self.assertEqual(evidence["status"], "stage2_checkpoint_ready")
        self.assertEqual(evidence["latest_stage2_checkpoint"]["step"], 2)
        self.assertTrue(evidence["stage_manifest"]["exists"])
        self.assertEqual(evidence["latest_stage2_log_record"]["global_step"], 2)
        self.assertEqual(len(evidence["stage_logs"]), 1)

    def test_collects_stage2_progress_without_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "stage2_running"
            log_jsonl = run_dir / "training" / "stage2_e2e" / "v0" / "logging.jsonl"
            log_jsonl.parent.mkdir(parents=True)
            log_jsonl.write_text(
                json.dumps({"global_step/max_steps": "40/250", "loss": 0.96, "memory(GiB)": 78.11}) + "\n",
                encoding="utf-8",
            )

            evidence = collect_training_run_evidence("running", run_dir)

        self.assertEqual(evidence["status"], "running_or_incomplete")
        self.assertEqual(evidence["latest_stage2_progress"]["current"], 40)
        self.assertEqual(evidence["latest_stage2_progress"]["total"], 250)
        self.assertAlmostEqual(evidence["latest_stage2_progress"]["fraction"], 0.16)

    def test_collects_highest_stage2_progress_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "stage2_running"
            log_jsonl = run_dir / "training" / "stage2_e2e" / "v0" / "logging.jsonl"
            log_jsonl.parent.mkdir(parents=True)
            log_jsonl.write_text(
                json.dumps({"global_step/max_steps": "1/250", "loss": 1.2}) + "\n"
                + json.dumps({"global_step/max_steps": "50/250", "loss": 0.9}) + "\n",
                encoding="utf-8",
            )

            evidence = collect_training_run_evidence("running", run_dir)

        self.assertEqual(evidence["latest_stage2_progress"]["current"], 50)
        self.assertEqual(evidence["latest_stage2_log_record"]["loss"], 0.9)

    def test_marks_killed_stage2_log_as_failed_or_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "stage2_killed"
            log_dir = run_dir / "training" / "logs"
            log_dir.mkdir(parents=True)
            (log_dir / "stage2_e2e.log").write_text(
                "Train:   0%|          | 0/2\n"
                "/recipe/stage2_e2e.sh: line 73:    59 Killed                  swift_direct_sft sft\n"
                "Terminated\n",
                encoding="utf-8",
            )

            evidence = collect_training_run_evidence("killed", run_dir)

        self.assertEqual(evidence["status"], "failed_or_interrupted")
        self.assertEqual(evidence["failure_markers"][0]["kind"], "process_killed")
        self.assertIn("stage2_e2e.log", evidence["failure_markers"][0]["path"])

    def test_marks_killed_stage2_log_after_checkpoint_without_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "stage2_killed_after_checkpoint"
            checkpoint = run_dir / "training" / "stage2_e2e" / "v0" / "checkpoint-200"
            checkpoint.mkdir(parents=True)
            log_dir = run_dir / "training" / "logs"
            log_dir.mkdir(parents=True)
            (log_dir / "stage2_e2e.log").write_text(
                "{'global_step/max_steps': '200/250'}\n"
                "/recipe/stage2_e2e.sh: line 72:   115 Killed swift_direct_sft sft\n"
                "Terminated\n",
                encoding="utf-8",
            )

            evidence = collect_training_run_evidence("killed", run_dir)

        self.assertEqual(evidence["status"], "failed_or_interrupted_after_checkpoint")
        self.assertEqual(evidence["latest_stage2_checkpoint"]["step"], 200)
        self.assertFalse(evidence["stage_manifest"]["exists"])

    def test_collects_missing_training_run_without_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            payload = collect_onevl_reproduction_evidence(
                exact_run_dir=Path(tmp_dir) / "missing_exact",
                training_runs={"queued": Path(tmp_dir) / "missing_stage2"},
                inference_runs={"queued_infer": Path(tmp_dir) / "missing_infer"},
            )

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["exact_metric"]["status"], "missing_run_dir")
        self.assertEqual(payload["training_runs"]["queued"]["status"], "missing_run_dir")
        self.assertEqual(payload["inference_runs"]["queued_infer"]["status"], "missing_run_dir")

    def test_collects_inference_predictions_without_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "infer"
            split_dir = run_dir / "_splits_123"
            split_dir.mkdir(parents=True)
            (run_dir / "onevl_navsim_predictions.json").write_text(
                json.dumps([{"token": "a"}, {"token": "b"}]),
                encoding="utf-8",
            )
            (split_dir / "predict_0.json").write_text(json.dumps([{"token": "a"}]), encoding="utf-8")

            evidence = collect_inference_run_evidence("ckpt", run_dir)

        self.assertEqual(evidence["status"], "predictions_ready")
        self.assertEqual(evidence["prediction_record_count"], 2)
        self.assertEqual(evidence["prediction_shard_count"], 1)
        self.assertFalse(evidence["files"]["eval_input"]["exists"])

    def test_collects_converted_inference_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "infer"
            run_dir.mkdir(parents=True)
            (run_dir / "onevl_navsim_predictions.json").write_text(
                json.dumps([{"token": "a"}]),
                encoding="utf-8",
            )
            (run_dir / "onevl_navsim_predictions_starvla.json").write_text(
                json.dumps([{"sample_id": "a"}]),
                encoding="utf-8",
            )
            (run_dir / "onevl_navsim_eval_input.json").write_text(
                json.dumps([{"token": "a"}]),
                encoding="utf-8",
            )

            evidence = collect_inference_run_evidence("ckpt", run_dir)

        self.assertEqual(evidence["status"], "converted_ready")
        self.assertEqual(evidence["prediction_record_count"], 1)
        self.assertEqual(evidence["starvla_prediction_record_count"], 1)
        self.assertEqual(evidence["eval_input_record_count"], 1)


if __name__ == "__main__":
    unittest.main()
