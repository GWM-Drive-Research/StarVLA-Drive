import math
import unittest

import numpy as np

from starVLA.eval.nuscenes_planning_eval import (
    _infer_run_id,
    planning_collision_metrics,
    planning_l2_baseline_metrics,
    planning_l2_metrics,
    planning_l2_readiness_gate,
)


class NuScenesPlanningEvalTest(unittest.TestCase):
    def test_reports_paper_shaped_l2_horizons(self) -> None:
        targets = np.zeros((2, 6, 6), dtype=np.float32)
        predictions = np.zeros((2, 6, 6), dtype=np.float32)
        predictions[:, 1, 0] = 1.0
        predictions[:, 3, 0] = 2.0
        predictions[:, 5, 0] = 3.0
        masks = np.ones((2, 6), dtype=np.bool_)

        metrics = planning_l2_metrics(predictions, targets, masks)

        self.assertEqual(metrics["records"], 2)
        self.assertEqual(metrics["valid_1s"], 2)
        self.assertEqual(metrics["l2_1s"], 1.0)
        self.assertEqual(metrics["l2_2s"], 2.0)
        self.assertEqual(metrics["l2_3s"], 3.0)
        self.assertEqual(metrics["l2_avg"], 2.0)

    def test_invalid_horizon_returns_nan_without_breaking_other_horizons(self) -> None:
        targets = np.zeros((1, 3, 6), dtype=np.float32)
        predictions = np.zeros((1, 3, 6), dtype=np.float32)
        masks = np.ones((1, 3), dtype=np.bool_)

        metrics = planning_l2_metrics(
            predictions,
            targets,
            masks,
            horizon_steps=(2, 4),
            horizon_names=("1s", "2s"),
        )

        self.assertEqual(metrics["l2_1s"], 0.0)
        self.assertTrue(math.isnan(metrics["l2_2s"]))
        self.assertEqual(metrics["l2_avg"], 0.0)

    def test_infers_actual_run_id_from_final_model_checkpoint(self) -> None:
        self.assertEqual(
            _infer_run_id("runs/starvla_nusc_fsdrive_full_r6/final_model", "config_run_id"),
            "starvla_nusc_fsdrive_full_r6",
        )
        self.assertEqual(
            _infer_run_id("runs/starvla_nusc_fsdrive_full_r6/final_model/pytorch_model.pt", "config_run_id"),
            "starvla_nusc_fsdrive_full_r6",
        )

    def test_collision_metrics_report_horizon_rates_when_future_agents_exist(self) -> None:
        predictions = np.zeros((2, 6, 6), dtype=np.float32)
        masks = np.ones((2, 6), dtype=np.bool_)
        future_agents = [
            {
                "boxes_xy_yaw_lw": np.asarray([[[0.0, 0.0, 0.0, 4.0, 2.0]]] * 6, dtype=np.float32),
                "mask": np.ones((6, 1), dtype=np.bool_),
            },
            {
                "boxes_xy_yaw_lw": np.asarray([[[20.0, 0.0, 0.0, 4.0, 2.0]]] * 6, dtype=np.float32),
                "mask": np.ones((6, 1), dtype=np.bool_),
            },
        ]

        metrics = planning_collision_metrics(predictions, masks, future_agents)

        self.assertTrue(metrics["collision_available"])
        self.assertEqual(metrics["collision_valid_1s"], 2)
        self.assertEqual(metrics["collision_count_1s"], 1)
        self.assertEqual(metrics["collision_rate_1s"], 0.5)
        self.assertEqual(metrics["collision_rate_avg"], 0.5)

    def test_collision_metrics_stay_unavailable_without_future_agents(self) -> None:
        predictions = np.zeros((1, 6, 6), dtype=np.float32)
        masks = np.ones((1, 6), dtype=np.bool_)

        metrics = planning_collision_metrics(predictions, masks, [None])

        self.assertFalse(metrics["collision_available"])
        self.assertTrue(math.isnan(metrics["collision_rate_avg"]))

    def test_l2_baselines_include_timestep_mean_and_zero(self) -> None:
        train_targets = np.asarray(
            [
                [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                [[3.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            ],
            dtype=np.float32,
        )
        train_masks = np.ones((2, 2), dtype=np.bool_)
        val_targets = np.asarray(
            [
                [[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
            ],
            dtype=np.float32,
        )
        val_masks = np.ones((1, 2), dtype=np.bool_)

        baselines = planning_l2_baseline_metrics(
            train_targets=train_targets,
            train_masks=train_masks,
            val_targets=val_targets,
            val_masks=val_masks,
            horizon_steps=(1, 2),
            horizon_names=("0.5s", "1s"),
        )

        self.assertEqual(baselines["train_records"], 2)
        self.assertEqual(baselines["val_records"], 1)
        self.assertEqual(baselines["zero"]["l2_avg"], 3.0)
        self.assertEqual(baselines["train_timestep_mean"]["l2_avg"], 0.0)
        self.assertEqual(baselines["train_timestep_mean"]["mean_xy"], [[2.0, 0.0], [4.0, 0.0]])

    def test_l2_readiness_gate_fails_when_model_only_matches_mean_baseline(self) -> None:
        metrics = {"records": 10, "l2_avg": 6.1}
        baselines = {
            "train_timestep_mean": {"l2_avg": 6.26},
            "zero": {"l2_avg": 10.58},
        }

        gate = planning_l2_readiness_gate(metrics, baselines, min_relative_improvement=0.05)

        self.assertFalse(gate["passed"])
        self.assertEqual(gate["status"], "fail")
        self.assertAlmostEqual(gate["relative_improvement_vs_timestep_mean"], (6.26 - 6.1) / 6.26)

    def test_l2_readiness_gate_passes_when_model_clearly_beats_mean_baseline(self) -> None:
        metrics = {"records": 10, "l2_avg": 5.5}
        baselines = {
            "train_timestep_mean": {"l2_avg": 6.26},
            "zero": {"l2_avg": 10.58},
        }

        gate = planning_l2_readiness_gate(metrics, baselines, min_relative_improvement=0.05)

        self.assertTrue(gate["passed"])
        self.assertEqual(gate["status"], "pass")


if __name__ == "__main__":
    unittest.main()
