import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path

from starVLA.tools.onevl_navsim_submission import (
    FORMAT_VERSION,
    build_onevl_navsim_submission,
    check_onevl_navsim_official_eval_inputs,
    read_navsim_token_map_csv,
    read_onevl_navsim_eval_predictions,
)


class FakeTrajectory:
    def __init__(self, poses):
        self.poses = poses


def install_fake_navsim() -> None:
    navsim = types.ModuleType("navsim")
    common = types.ModuleType("navsim.common")
    dataclasses = types.ModuleType("navsim.common.dataclasses")

    dataclasses.Trajectory = FakeTrajectory
    sys.modules["navsim"] = navsim
    sys.modules["navsim.common"] = common
    sys.modules["navsim.common.dataclasses"] = dataclasses


class OneVLNavsimSubmissionTest(unittest.TestCase):
    def tearDown(self) -> None:
        for name in ("navsim.common.dataclasses", "navsim.common", "navsim"):
            sys.modules.pop(name, None)

    def test_reads_onevl_eval_predictions_by_cur_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "eval.json"
            path.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "navsim_4s_test_00000001",
                                "pre_traj": [[float(i), 0.0, 0.0] for i in range(8)],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            predictions = read_onevl_navsim_eval_predictions(path)

        self.assertEqual(set(predictions), {"navsim_4s_test_00000001"})
        self.assertEqual(len(predictions["navsim_4s_test_00000001"]), 8)

    def test_reads_token_map_from_official_score_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "scores.csv"
            path.write_text(
                ",token,valid,cur_id,score\n0,abc,true,navsim_4s_test_00000001,1.0\n1,average,false,,0.5\n",
                encoding="utf-8",
            )

            mapping = read_navsim_token_map_csv(path)

        self.assertEqual(mapping, {"abc": "navsim_4s_test_00000001"})

    def test_builds_submission_pickle_with_navsim_trajectory_objects(self) -> None:
        install_fake_navsim()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            output_pickle = root / "submission.pkl"
            eval_json.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "navsim_4s_test_00000001",
                                "pre_traj": [[float(i), 1.0, 0.1] for i in range(8)],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            payload = build_onevl_navsim_submission(
                eval_json=eval_json,
                token_map_csv=token_csv,
                output_pickle=output_pickle,
            )
            self.assertTrue(output_pickle.exists())
            submission = pickle.loads(output_pickle.read_bytes())

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["submission_records"], 1)
        self.assertEqual(set(submission), {"first_stage_predictions", "second_stage_predictions"})
        self.assertEqual(len(submission["first_stage_predictions"][0]), 1)
        self.assertEqual(len(submission["second_stage_predictions"][0]), 1)

    def test_builds_submission_pickle_with_navsim_devkit_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "devkit"
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            output_pickle = root / "submission.pkl"
            self._write_fake_navsim_devkit(devkit)
            eval_json.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "navsim_4s_test_00000001",
                                "pre_traj": [[float(i), 1.0, 0.1] for i in range(8)],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            payload = build_onevl_navsim_submission(
                eval_json=eval_json,
                token_map_csv=token_csv,
                output_pickle=output_pickle,
                navsim_devkit_root=devkit,
            )

        self.assertEqual(payload["submission_records"], 1)
        self.assertEqual(payload["navsim_devkit_root"], str(devkit))

    def test_build_submission_ignores_invalid_predictions_outside_token_map(self) -> None:
        install_fake_navsim()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            output_pickle = root / "submission.pkl"
            eval_json.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {"id": "unused", "pre_traj": None},
                            {
                                "id": "navsim_4s_test_00000001",
                                "pre_traj": [[float(i), 1.0, 0.1] for i in range(8)],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            payload = build_onevl_navsim_submission(
                eval_json=eval_json,
                token_map_csv=token_csv,
                output_pickle=output_pickle,
            )

        self.assertEqual(payload["submission_records"], 1)
        self.assertEqual(payload["invalid_ids"], [])

    def test_strict_mode_fails_on_missing_cur_id(self) -> None:
        install_fake_navsim()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            eval_json.write_text(json.dumps({"predictions": []}), encoding="utf-8")
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                build_onevl_navsim_submission(
                    eval_json=eval_json,
                    token_map_csv=token_csv,
                    output_pickle=root / "submission.pkl",
                )

        self.assertIn("missing 1 cur_id", str(ctx.exception))

    def test_preflight_passes_with_importable_navsim_devkit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "devkit"
            metric_cache = root / "metric_cache"
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            self._write_fake_navsim_devkit(devkit)
            metric_cache.mkdir()
            (metric_cache / "metadata").mkdir()
            (metric_cache / "metadata" / "metadata_node_0.csv").write_text("token\nabc\n", encoding="utf-8")
            eval_json.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "navsim_4s_test_00000001",
                                "pre_traj": [[float(i), 0.0, 0.0] for i in range(8)],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            payload = check_onevl_navsim_official_eval_inputs(
                eval_json=eval_json,
                token_map_csv=token_csv,
                navsim_devkit_root=devkit,
                navsim_metric_cache=metric_cache,
                eval_python=sys.executable,
                base_env={},
            )

        self.assertEqual(payload["status"], "passed")
        self.assertEqual(payload["required_prediction_ids"], 1)
        self.assertEqual(payload["valid_required_predictions"], 1)
        self.assertEqual(payload["required_metric_cache_tokens"], 1)
        self.assertEqual(payload["navsim_metric_cache_tokens"], 1)
        self.assertEqual(payload["missing_metric_cache_tokens_count"], 0)
        self.assertEqual(payload["issues"], [])

    def test_preflight_blocks_when_metric_cache_tokens_do_not_cover_token_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "devkit"
            metric_cache = root / "metric_cache"
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            self._write_fake_navsim_devkit(devkit)
            (metric_cache / "metadata").mkdir(parents=True)
            (metric_cache / "metadata" / "metadata_node_0.csv").write_text(
                "file_name\n/tmp/cache/wrong_token/metric_cache.pkl\n",
                encoding="utf-8",
            )
            eval_json.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "id": "navsim_4s_test_00000001",
                                "pre_traj": [[float(i), 0.0, 0.0] for i in range(8)],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            payload = check_onevl_navsim_official_eval_inputs(
                eval_json=eval_json,
                token_map_csv=token_csv,
                navsim_devkit_root=devkit,
                navsim_metric_cache=metric_cache,
                eval_python=sys.executable,
                base_env={},
            )

        self.assertEqual(payload["status"], "blocked")
        self.assertEqual(payload["required_metric_cache_tokens"], 1)
        self.assertEqual(payload["navsim_metric_cache_tokens"], 1)
        self.assertEqual(payload["missing_metric_cache_tokens"], ["abc"])
        self.assertIn("missing navsim_metric_cache tokens: 1", "\n".join(payload["issues"]))

    def test_preflight_blocks_when_navsim_trajectory_is_not_importable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            devkit = root / "devkit"
            metric_cache = root / "metric_cache"
            eval_json = root / "eval.json"
            token_csv = root / "scores.csv"
            (devkit / "navsim" / "planning" / "script").mkdir(parents=True)
            (devkit / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py").write_text("", encoding="utf-8")
            metric_cache.mkdir()
            eval_json.write_text(json.dumps({"predictions": []}), encoding="utf-8")
            token_csv.write_text("token,cur_id\nabc,navsim_4s_test_00000001\n", encoding="utf-8")

            payload = check_onevl_navsim_official_eval_inputs(
                eval_json=eval_json,
                token_map_csv=token_csv,
                navsim_devkit_root=devkit,
                navsim_metric_cache=metric_cache,
                eval_python=sys.executable,
                base_env={},
            )

        self.assertEqual(payload["status"], "blocked")
        self.assertIn("NAVSIM Trajectory import failed", "\n".join(payload["issues"]))
        self.assertIn("missing required eval predictions", "\n".join(payload["issues"]))
        self.assertIn("missing navsim_metric_cache metadata CSV", "\n".join(payload["issues"]))

    @staticmethod
    def _write_fake_navsim_devkit(devkit: Path) -> None:
        (devkit / "navsim" / "common").mkdir(parents=True)
        (devkit / "navsim" / "planning" / "script").mkdir(parents=True)
        (devkit / "navsim" / "__init__.py").write_text("", encoding="utf-8")
        (devkit / "navsim" / "common" / "__init__.py").write_text("", encoding="utf-8")
        (devkit / "navsim" / "common" / "dataclasses.py").write_text(
            "class Trajectory:\n    def __init__(self, poses):\n        self.poses = poses\n",
            encoding="utf-8",
        )
        (devkit / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py").write_text("", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
