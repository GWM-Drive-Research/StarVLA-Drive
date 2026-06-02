import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.collect_colavla_evidence import (
    collect_colavla_evidence,
    collect_latest_train_iteration,
    collect_metrics,
    parse_train_iteration_line,
)


class CollectColaVLAEvidenceTest(unittest.TestCase):
    def test_parses_iteration_line(self) -> None:
        parsed = parse_train_iteration_line(
            "2026-06-01 - INFO - Iter [350/35160]\t"
            "lr: 7.985e-06, eta: 1 day, 21:53:29, "
            "loss_s6_last_point: 2.9412, loss: 983.2630, grad_norm: 18464.1897",
            source_path="train.log",
        )

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.iteration, 350)
        self.assertEqual(parsed.max_iteration, 35160)
        self.assertAlmostEqual(parsed.fields["loss_s6_last_point"], 2.9412)
        self.assertAlmostEqual(parsed.fields["lr"], 7.985e-06)
        self.assertNotIn("eta", parsed.fields)
        self.assertNotIn("21", parsed.fields)
        self.assertEqual(parsed.source_path, "train.log")

    def test_collects_latest_train_checkpoint_metrics_and_source_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            code_root = root / "code"
            run_dir.mkdir()
            code_root.mkdir()
            (run_dir / "train.log").write_text(
                "\n".join(
                    [
                        "Iter [100/35160]\tloss: 10.0, loss_s6_last_point: 5.0",
                        "Iter [350/35160]\tloss: 3.0, loss_s6_last_point: 2.9",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / "iter_2000.pth").write_bytes(b"checkpoint")
            (run_dir / "colavla_metric_summary.json").write_text(
                json.dumps(
                    {
                        "mean_l2": 0.31,
                        "l2_1s": 0.14,
                        "l2_2s": 0.28,
                        "l2_3s": 0.50,
                        "classification": 0.69,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (code_root / "starvla_upstream_source_manifest.json").write_text(
                json.dumps(
                    {
                        "algorithm": "colavla",
                        "upstream_root": "third_party/colavla",
                        "source_remote": "https://github.com/pqh22/ColaVLA",
                        "source_revision": "abc123",
                        "files_copied": 219,
                        "missing_required_paths": [],
                        "private_path_violations": [],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            payload = collect_colavla_evidence(run_dir=run_dir, code_root=code_root, run_id="run")

            self.assertEqual(payload["latest_iteration"]["iteration"], 350)
            self.assertEqual(payload["latest_checkpoint"]["iteration"], 2000)
            self.assertTrue(payload["metrics"]["gate"]["passed"])
            self.assertEqual(payload["source_manifest"]["source_revision"], "abc123")

    def test_collects_latest_train_iteration_from_nested_torchrun_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            nested_log = run_dir / "torchrun_logs" / "none_abc" / "attempt_0" / "0" / "stderr.log"
            nested_log.parent.mkdir(parents=True)
            (run_dir / "train.log").write_text(
                "Iter [350/4000]\tloss: 3.0, loss_s6_last_point: 2.9\n",
                encoding="utf-8",
            )
            nested_log.write_text(
                "Iter [800/4000]\tloss: 1.0, loss_s6_last_point: 0.9\n",
                encoding="utf-8",
            )

            latest = collect_latest_train_iteration(run_dir)

            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.iteration, 800)
            self.assertEqual(latest.source_path, str(nested_log))

    def test_metric_summary_preserves_planning_eval_auxiliary_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "colavla_metric_summary.json").write_text(
                json.dumps(
                    {
                        "mean_l2": 0.60,
                        "l2_1s": 0.37,
                        "l2_2s": 0.56,
                        "l2_3s": 0.87,
                        "max_mean_l2_gate": 1.5,
                        "max_l2_3s_gate": 2.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / "colavla_planning_eval.txt").write_text(
                "\n".join(
                    [
                        "mean_plan_obj_box_col: 0.0071628573289053855",
                        "mean_plan_boundary: 0.12730350980009117",
                        "mean_l2: 0.6028605095746644",
                        "Classification Accuracy: 0.6828 (4110/6019)",
                        "plan_obj_box_col_1s: 0.0007814026176987692",
                        "l2_1s: 0.3693170715865804",
                        "l2_2s: 0.5661141383777317",
                        "l2_3s: 0.8731503187596812",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            payload = collect_metrics(run_dir)

            self.assertIsNotNone(payload)
            assert payload is not None
            self.assertEqual(payload["source_path"], str(run_dir / "colavla_metric_summary.json"))
            self.assertEqual(payload["text_source_paths"], [str(run_dir / "colavla_planning_eval.txt")])
            self.assertTrue(payload["gate"]["passed"])
            self.assertEqual(payload["metrics"], {"mean_l2": 0.60, "l2_1s": 0.37, "l2_2s": 0.56, "l2_3s": 0.87})
            self.assertAlmostEqual(payload["auxiliary_metrics"]["classification_accuracy"], 0.6828)
            self.assertEqual(payload["auxiliary_metrics"]["classification_correct"], 4110.0)
            self.assertEqual(payload["auxiliary_metrics"]["classification_total"], 6019.0)
            self.assertAlmostEqual(payload["auxiliary_metrics"]["mean_plan_obj_box_col"], 0.0071628573289053855)
            self.assertAlmostEqual(payload["auxiliary_metrics"]["mean_plan_boundary"], 0.12730350980009117)
            self.assertNotIn("max_mean_l2_gate", payload["auxiliary_metrics"])

    def test_metric_text_failure_is_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "colavla_planning_eval.txt").write_text(
                "mean_l2: 6.39\nl2_1s: 3.76\nl2_2s: 6.39\nl2_3s: 9.02\n",
                encoding="utf-8",
            )

            metrics = collect_metrics(run_dir)

            self.assertIsNotNone(metrics)
            assert metrics is not None
            self.assertFalse(metrics["gate"]["passed"])
            self.assertFalse(metrics["gate"]["per_metric"]["mean_l2"])
            self.assertFalse(metrics["gate"]["per_metric"]["l2_3s"])
            self.assertEqual(metrics["auxiliary_metrics"], {})

    def test_metric_text_nonfinite_failure_is_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "colavla_planning_eval.txt").write_text(
                "\n".join(
                    [
                        "mean_plan_obj_box_col: 0.0003907013088493846",
                        "mean_plan_boundary: 0.0",
                        "mean_l2: nan",
                        "Classification Accuracy: 0.1758 (1058/6019)",
                        "l2_1s: nan",
                        "l2_2s: nan",
                        "l2_3s: nan",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            metrics = collect_metrics(run_dir)

            self.assertIsNotNone(metrics)
            assert metrics is not None
            self.assertFalse(metrics["gate"]["passed"])
            self.assertFalse(metrics["gate"]["finite"]["mean_l2"])
            self.assertFalse(metrics["gate"]["finite"]["l2_3s"])
            self.assertAlmostEqual(metrics["auxiliary_metrics"]["classification_accuracy"], 0.1758)
            self.assertEqual(metrics["auxiliary_metrics"]["classification_correct"], 1058.0)
            self.assertEqual(metrics["auxiliary_metrics"]["classification_total"], 6019.0)

    def test_collects_latest_checkpoint_metric_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "colavla_metric_summary_iter500_existing_preds.json").write_text(
                json.dumps(
                    {
                        "mean_l2": 2.22,
                        "l2_1s": 1.38,
                        "l2_2s": 2.18,
                        "l2_3s": 3.10,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run_dir / "colavla_metric_summary_iter1000_existing_preds.json").write_text(
                json.dumps(
                    {
                        "mean_l2": 1.20,
                        "l2_1s": 0.80,
                        "l2_2s": 1.15,
                        "l2_3s": 1.65,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            metrics = collect_metrics(run_dir)

            self.assertIsNotNone(metrics)
            assert metrics is not None
            self.assertEqual(metrics["checkpoint_iteration"], 1000)
            self.assertTrue(metrics["source_path"].endswith("colavla_metric_summary_iter1000_existing_preds.json"))
            self.assertTrue(metrics["gate"]["passed"])


if __name__ == "__main__":
    unittest.main()
