import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.collect_unidrivevla_nuscenes_metric import (
    FORMAT_VERSION,
    PLANNING_BOUNDARY_CLAIM,
    TRACKING_BOUNDARY_CLAIM,
    collect_unidrivevla_nuscenes_metric,
    main,
    parse_detection_eval_log,
)


EVAL_LOG = """mAP: 0.3959
mATE: 0.6505
mASE: 0.2873
mAOE: 0.7078
mAVE: 0.7982
mAAE: 0.2101
NDS: 0.4326
"""


class CollectUniDriveVLANuScenesMetricTest(unittest.TestCase):
    def test_parses_detection_eval_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "eval.log"
            path.write_text(EVAL_LOG, encoding="utf-8")

            metrics = parse_detection_eval_log(path)

        self.assertAlmostEqual(metrics["mean_ap"], 0.3959)
        self.assertAlmostEqual(metrics["nd_score"], 0.4326)
        self.assertAlmostEqual(metrics["tp_errors"]["trans_err"], 0.6505)

    def test_collects_partial_official_metric_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            evidence_summary = _write_json(
                root / "evidence_summary.json",
                {
                    "format": "starvla_unidrivevla_nuscenes_stage3_evidence_summary_v1",
                    "stage3_eval_job": {"job_id": "dlc-test", "status": "Succeeded"},
                    "upstream_revision": "abc123",
                    "metrics": {
                        "detection": {
                            "mean_ap": 0.39592470986692224,
                            "nd_score": 0.4325672633535172,
                            "tp_errors": {
                                "trans_err": 0.6505176532259525,
                                "scale_err": 0.2873045568340379,
                                "orient_err": 0.7078326825263358,
                                "vel_err": 0.7981537068827707,
                                "attr_err": 0.21014231633034292,
                            },
                        }
                    },
                },
            )
            finite_scan = _write_json(
                root / "finite_scan.json",
                {
                    "samples": 6019,
                    "boxes_3d": {"finite": 10, "nonfinite": 0, "total": 10},
                    "final_planning": {"finite": 2, "nonfinite": 0, "total": 2},
                },
            )
            tracking_metrics = _write_json(
                root / "tracking_metrics.json",
                {"amota": 0.09776768897237918, "amotp": 1.6367986482286947, "recall": 0.44255603919103154},
            )
            map_ret = _write_json(
                root / "map_ret.json",
                {"metrics": {"mAP_normal": 0.519832032966719, "ped_crossing": 0.45920451409349594}},
            )
            motion_ret = _write_json(root / "motion_ret.json", {"car_EPA": 0.4033976150291896})
            planning_ret = _write_json(
                root / "planning_ret.json",
                {"L2": 1.0815064907073975, "obj_col": 0.006186103913933039},
            )

            payload = collect_unidrivevla_nuscenes_metric(
                evidence_summary=evidence_summary,
                finite_scan=finite_scan,
                tracking_metrics=tracking_metrics,
                map_ret=map_ret,
                motion_ret=motion_ret,
                planning_ret=planning_ret,
            )

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["claim_level"], "official_metric_comparable_partial")
        self.assertFalse(payload["faithful_reproduction_ready"])
        self.assertEqual(payload["fidelity_audit"]["claim_level"], "official_metric_comparable_partial")
        self.assertFalse(payload["fidelity_audit"]["faithful_reproduction_ready"])
        self.assertIn(
            "tracking_motfix_nonzero_but_not_paper_comparable",
            payload["fidelity_audit"]["blockers"],
        )
        self.assertIn(
            "strict_planning_artifact_exists_but_bev_planning_parity_missing",
            payload["fidelity_audit"]["blockers"],
        )
        self.assertIn("detection", payload["official_metric_comparable_surfaces"])
        self.assertIn("map", payload["official_metric_comparable_surfaces"])
        self.assertIn("tracking", payload["not_paper_comparable_surfaces"])
        self.assertIn("planning", payload["not_paper_comparable_surfaces"])
        self.assertEqual(payload["finite_scan"]["samples"], 6019)
        self.assertAlmostEqual(payload["metrics"]["detection"]["delta_vs_paper"]["mean_ap"], -0.0010752901330777467)
        self.assertEqual(payload["metrics"]["tracking"]["claim"], TRACKING_BOUNDARY_CLAIM)
        self.assertTrue(payload["metrics"]["tracking"]["motfix_required"])
        self.assertTrue(payload["metrics"]["tracking"]["metric_nonzero_after_motfix"])
        self.assertFalse(payload["metrics"]["tracking"]["paper_comparable"])
        self.assertEqual(payload["metrics"]["planning"]["claim"], PLANNING_BOUNDARY_CLAIM)
        self.assertTrue(payload["metrics"]["planning"]["strict_planning_artifact_exists"])
        self.assertFalse(payload["metrics"]["planning"]["bev_planning_parity_ready"])
        self.assertFalse(payload["metrics"]["planning"]["paper_comparable"])
        self.assertIn("BEV segmentation PKL", payload["metrics"]["planning"]["missing_parity_artifacts"][0])

    def test_cli_writes_metric_artifact_with_eval_log_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            eval_log = root / "eval.log"
            eval_log.write_text(EVAL_LOG, encoding="utf-8")
            finite_scan = _write_json(root / "finite_scan.json", {"samples": 3})
            output = root / "unidrive_metric.json"

            exit_code = main(["--eval-log", str(eval_log), "--finite-scan", str(finite_scan), "--output", str(output)])
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["metrics"]["detection"]["mean_ap"], 0.3959)
        self.assertEqual(payload["finite_scan"]["samples"], 3)
        self.assertEqual(payload["source_paths"]["eval_log"], str(eval_log))


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main()
