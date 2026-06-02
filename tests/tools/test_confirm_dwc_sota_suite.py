import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.confirm_dwc_sota_suite import (
    FORMAT_VERSION,
    build_dwc_sota_suite_confirmation,
    main,
)


class ConfirmDwcSotaSuiteTest(unittest.TestCase):
    def test_confirmed_when_training_and_all_official_gates_are_ready(self) -> None:
        report = build_dwc_sota_suite_confirmation(
            sota_training_matrix=_sota_matrix(("sota_training_ready", "sota_training_ready")),
            leaderboard=_leaderboard(("pass", "pass")),
            official_gates=_official_gates(official_ready=2, official_pending=0),
            reproduction_fidelity=_fidelity(ready=2, frameworks=2),
            goal_readiness={"overall_status": "complete", "blocking_items": []},
        )

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["status"], "confirmed")
        self.assertEqual(report["training_claim"], "standard_sota_training_confirmed")
        self.assertEqual(report["horizontal_comparison"], "official_metrics_ready")
        self.assertEqual(report["sota_claim"], "ready")
        self.assertEqual(report["blocking_items"], [])

    def test_blocked_report_keeps_trainability_comparison_and_p2_boundaries_separate(self) -> None:
        report = build_dwc_sota_suite_confirmation(
            sota_training_matrix=_sota_matrix(
                (
                    "official_metric_pending",
                    "compatibility_training_ready_claim_review_required",
                    "sota_training_ready",
                )
            ),
            leaderboard=_leaderboard(("pass", "pending")),
            official_gates=_official_gates(official_ready=1, official_pending=1),
            reproduction_fidelity=_fidelity(ready=0, frameworks=3),
            goal_readiness={
                "overall_status": "evidence_blocked_missing_real_data",
                "blocking_items": ["strict_matrix_sota_training_not_ready"],
            },
            p2_pretraining_trainability={
                "status": "pass",
                "summary": {"cases": 2, "framework_device_rows": 4, "passed": 4, "failed": 0},
            },
        )

        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["training_claim"], "dwc_trainability_confirmed_standard_sota_pending")
        self.assertEqual(report["horizontal_comparison"], "partial_official_metrics")
        self.assertEqual(report["sota_claim"], "blocked")
        self.assertEqual(report["summary"]["standard_sota_training_ready"], 1)
        self.assertEqual(report["summary"]["faithful_reproduction_ready"], 0)
        self.assertEqual(report["summary"]["p2_pretraining_passed"], 4)
        self.assertIn("standard_sota_training_ready:1/3", report["blocking_items"])
        self.assertIn("faithful_reproduction_ready:0/3", report["blocking_items"])
        self.assertIn("official_pending_gates:1", report["blocking_items"])
        self.assertIn("goal_readiness:strict_matrix_sota_training_not_ready", report["blocking_items"])
        self.assertIn(
            "p2_pretraining_only_does_not_count_as_trajectory_action_sota",
            report["claim_boundary"],
        )

    def test_cli_writes_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            matrix_path = root / "sota_training_matrix.json"
            leaderboard_path = root / "leaderboard.json"
            gates_path = root / "official_gates.json"
            fidelity_path = root / "fidelity.json"
            output_json = root / "confirmation.json"
            output_md = root / "confirmation.md"

            matrix_path.write_text(json.dumps(_sota_matrix(("sota_training_ready",))), encoding="utf-8")
            leaderboard_path.write_text(json.dumps(_leaderboard(("pass",))), encoding="utf-8")
            gates_path.write_text(json.dumps(_official_gates(official_ready=1, official_pending=0)), encoding="utf-8")
            fidelity_path.write_text(json.dumps(_fidelity(ready=1, frameworks=1)), encoding="utf-8")

            exit_code = main(
                [
                    "--sota-training-matrix",
                    str(matrix_path),
                    "--leaderboard",
                    str(leaderboard_path),
                    "--official-gates",
                    str(gates_path),
                    "--reproduction-fidelity",
                    str(fidelity_path),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "confirmed")
        self.assertIn("DWC SOTA Suite Confirmation", markdown)


def _sota_matrix(statuses: tuple[str, ...]) -> dict[str, object]:
    return {
        "format": "starvla_sota_training_matrix_v1",
        "summary": {
            "frameworks": len(statuses),
            "dwc_launch_ready": len(statuses),
            "real_trainable": len(statuses),
            "official_metric_comparable": sum(status == "sota_training_ready" for status in statuses),
            "sota_training_ready": sum(status == "sota_training_ready" for status in statuses),
        },
        "framework_rows": [
            {
                "framework": f"Framework{index}",
                "dataset": "NAVSIM/OpenScene",
                "standard_sota_training_status": status,
                "dwc_launch_status": "ready",
                "trainability_status": "real_trainable",
                "comparison_status": "official_metric_comparable"
                if status == "sota_training_ready"
                else "trainable_metric_pending",
                "blockers": [] if status == "sota_training_ready" else [status],
            }
            for index, status in enumerate(statuses)
        ],
    }


def _leaderboard(statuses: tuple[str, ...]) -> list[dict[str, object]]:
    return [
        {
            "dataset": "NAVSIM/OpenScene",
            "benchmark": "navsim",
            "framework": f"Framework{index}",
            "metric_scope": "official_navsim",
            "claim_level": "official_reproduction",
            "status": status,
            "records": 128,
            "primary_metric_name": "pdms",
            "primary_metric": 0.5,
        }
        for index, status in enumerate(statuses)
    ]


def _official_gates(*, official_ready: int, official_pending: int) -> dict[str, object]:
    rows = [
        {
            "dataset": f"Dataset{index}",
            "benchmark": f"benchmark{index}",
            "status": "official_metric_ready",
            "official_claim_ready": True,
            "primary_metric_name": "score",
            "primary_metric": 0.1,
        }
        for index in range(official_ready)
    ]
    rows.extend(
        {
            "dataset": f"PendingDataset{index}",
            "benchmark": f"pending{index}",
            "status": "official_artifact_missing",
            "official_claim_ready": False,
            "primary_metric_name": "score",
            "primary_metric": None,
        }
        for index in range(official_pending)
    )
    return {
        "format": "starvla_official_benchmark_gates_v1",
        "summary": {
            "total": official_ready + official_pending,
            "official_ready": official_ready,
            "official_pending": official_pending,
            "invalid_artifacts": 0,
        },
        "gates": rows,
    }


def _fidelity(*, ready: int, frameworks: int) -> dict[str, object]:
    return {
        "format": "starvla_reproduction_fidelity_audit_v1",
        "summary": {
            "frameworks": frameworks,
            "faithful_reproduction_ready": ready,
            "blocked": frameworks - ready,
        },
        "framework_rows": [
            {
                "framework": f"Framework{index}",
                "fidelity_status": "faithful_reproduction_ready"
                if index < ready
                else "blocked_fidelity_artifacts",
            }
            for index in range(frameworks)
        ],
    }


if __name__ == "__main__":
    unittest.main()
