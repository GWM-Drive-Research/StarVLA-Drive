import json
import tempfile
import unittest
from pathlib import Path

from starVLA.eval.navsim_score_artifact import (
    FORMAT_VERSION,
    NAVSIM_MIN_OFFICIAL_VALID_RECORDS,
    main,
    summarize_navsim_score_csv,
)
from starVLA.eval.official_benchmark_gates import build_official_benchmark_gates
from starVLA.eval.unified_leaderboard import record_from_navsim_metrics

CSV_TEXT = """token,valid,score,ego_progress_stage_one,lane_keeping_stage_one
a,true,0.5,0.2,1.0
b,True,0.25,0.1,1.0
c,false,0.9,0.9,0.0
"""


def official_csv_text(rows: int = NAVSIM_MIN_OFFICIAL_VALID_RECORDS) -> str:
    body = "\n".join(f"token_{index},true,0.5" for index in range(rows))
    summaries = "\n".join(
        (
            "extended_pdm_score_stage_one,true,0.7",
            "extended_pdm_score_stage_two,true,0.3",
            "extended_pdm_score_combined,true,0.21",
        )
    )
    return "token,valid,score\n" + body + "\n" + summaries + "\n"


class NavsimScoreArtifactTest(unittest.TestCase):
    def test_smoke_csv_summary_keeps_official_claim_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "navsim_scores.csv"
            csv_path.write_text(CSV_TEXT, encoding="utf-8")

            metrics = summarize_navsim_score_csv(
                csv_path,
                split="navhard_two_stage",
                claim_scope="smoke",
                max_scenes=2,
            )
            metrics_path = Path(tmp_dir) / "navsim_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            gate = build_official_benchmark_gates(navsim_metrics_path=metrics_path)[0]
            row = record_from_navsim_metrics(metrics, artifact_path=metrics_path)

        self.assertEqual(metrics["format"], FORMAT_VERSION)
        self.assertEqual(metrics["metric_scope"], "official_navsim_smoke")
        self.assertEqual(metrics["records"], 3)
        self.assertEqual(metrics["valid_records"], 2)
        self.assertAlmostEqual(metrics["score_mean"], 0.375)
        self.assertNotIn("pdms", metrics)
        self.assertFalse(gate.official_claim_ready)
        self.assertEqual(gate.status, "official_artifact_invalid")
        self.assertEqual(row.primary_metric_name, "score_mean")
        self.assertEqual(row.primary_metric, 0.375)
        self.assertEqual(row.claim_level, "smoke_or_compatibility")

    def test_official_csv_summary_can_export_pdms_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "navsim_scores.csv"
            csv_path.write_text(official_csv_text(), encoding="utf-8")

            metrics = summarize_navsim_score_csv(
                csv_path,
                split="navhard_two_stage",
                claim_scope="official",
            )
            metrics_path = Path(tmp_dir) / "navsim_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            gate = build_official_benchmark_gates(navsim_metrics_path=metrics_path)[0]

        self.assertEqual(metrics["metric_scope"], "official_navsim")
        self.assertEqual(metrics["pdms"], 0.21)
        self.assertEqual(metrics["pdms_source"], "extended_pdm_score_combined")
        self.assertEqual(metrics["score_mean"], 0.5)
        self.assertEqual(metrics["valid_records"], NAVSIM_MIN_OFFICIAL_VALID_RECORDS + 3)
        self.assertEqual(metrics["valid_scenario_records"], NAVSIM_MIN_OFFICIAL_VALID_RECORDS)
        self.assertEqual(metrics["summary_records"], 3)
        self.assertTrue(gate.official_claim_ready)
        self.assertEqual(gate.primary_metric_name, "pdms")
        self.assertEqual(gate.primary_metric, 0.21)

    def test_official_single_stage_average_row_can_export_pdms_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            rows = "\n".join(f"token_{index},true,0.5" for index in range(NAVSIM_MIN_OFFICIAL_VALID_RECORDS))
            csv_path = Path(tmp_dir) / "navsim_scores.csv"
            csv_path.write_text("token,valid,score\n" + rows + "\naverage,false,0.5\n", encoding="utf-8")

            metrics = summarize_navsim_score_csv(
                csv_path,
                split="navtest",
                claim_scope="official",
            )

        self.assertEqual(metrics["pdms"], 0.5)
        self.assertEqual(metrics["pdms_source"], "average")
        self.assertEqual(metrics["summary_records"], 1)
        self.assertEqual(metrics["valid_scenario_records"], NAVSIM_MIN_OFFICIAL_VALID_RECORDS)

    def test_summary_rows_do_not_satisfy_official_minimum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "navsim_scores.csv"
            csv_path.write_text(official_csv_text(rows=2), encoding="utf-8")

            with self.assertRaises(ValueError):
                summarize_navsim_score_csv(
                    csv_path,
                    split="navhard_two_stage",
                    claim_scope="official",
                )

    def test_tiny_csv_cannot_be_promoted_to_official_pdms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "navsim_scores.csv"
            csv_path.write_text(CSV_TEXT, encoding="utf-8")

            with self.assertRaises(ValueError):
                summarize_navsim_score_csv(
                    csv_path,
                    split="navhard_two_stage",
                    claim_scope="official",
                )

    def test_cli_writes_json_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            csv_path = root / "navsim_scores.csv"
            output_path = root / "navsim_metrics.json"
            csv_path.write_text(CSV_TEXT, encoding="utf-8")

            exit_code = main(
                [
                    str(csv_path),
                    "--split",
                    "navhard_two_stage",
                    "--claim-scope",
                    "smoke",
                    "--max-scenes",
                    "2",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["metric_scope"], "official_navsim_smoke")
        self.assertEqual(payload["max_scenes"], 2)

    def test_empty_valid_scores_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "navsim_scores.csv"
            csv_path.write_text("token,valid,score\na,false,0.5\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                summarize_navsim_score_csv(csv_path)


if __name__ == "__main__":
    unittest.main()
