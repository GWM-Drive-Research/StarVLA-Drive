import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from starVLA.eval.bench2drive_eval import (
    Bench2DriveControlExportConfig,
    export_bench2drive_control_jsonl,
    validate_bench2drive_control_jsonl,
    validate_bench2drive_manifest_actions,
)
from starVLA.eval.navsim_eval import NavsimOfficialEvalConfig, build_navsim_official_command, evaluate_navsim_manifest
from starVLA.eval.nuscenes_open_loop import evaluate_nuscenes_open_loop
from starVLA.eval.waymo_e2e_export import (
    WaymoE2EExportConfig,
    export_waymo_e2e_predictions,
    export_waymo_e2e_submission_json,
    export_waymo_e2e_submission_proto,
    resample_waymo_e2e_trajectory,
    validate_waymo_e2e_prediction_jsonl,
    validate_waymo_e2e_submission_proto,
)


class DrivingEvalSmokeTest(unittest.TestCase):
    def test_navsim_fixture_eval_writes_metrics_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "navsim_metrics.json"
            metrics = evaluate_navsim_manifest(
                "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
                output_path=output_path,
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(metrics["benchmark"], "navsim")
        self.assertEqual(metrics["metric_scope"], "fixture_open_loop_proxy")
        self.assertEqual(payload["records"], 1)
        self.assertEqual(payload["ade"], 0.0)
        self.assertEqual(payload["fde"], 0.0)

    def test_navsim_official_command_uses_devkit_python_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            entrypoint = root / "navsim" / "planning" / "script" / "run_pdm_score.py"
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_text("# official entrypoint\n", encoding="utf-8")
            config = NavsimOfficialEvalConfig(
                devkit_root=root,
                agent_config="starvla_agent",
                output_dir=root / "out",
                experiment_name="starvla_review",
            )

            command = build_navsim_official_command(config)

        self.assertEqual(command[0], "python")
        self.assertEqual(command[1], str(entrypoint))
        self.assertIn("agent=starvla_agent", command)
        self.assertIn("experiment_name=starvla_review", command)

    def test_waymo_fixture_export_writes_prediction_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "waymo_predictions.jsonl"
            count = export_waymo_e2e_predictions(
                "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl",
                output_path,
            )
            rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            validation = validate_waymo_e2e_prediction_jsonl(output_path)

        self.assertEqual(count, 1)
        self.assertEqual(rows[0]["dataset"], "waymo_e2e")
        self.assertEqual(rows[0]["submission_type"], "E2ED_SUBMISSION")
        self.assertEqual(rows[0]["frame_name"], "waymo-e2e-scene-1")
        self.assertEqual(len(rows[0]["trajectory"]["pos_x"]), 20)
        self.assertEqual(len(rows[0]["trajectory"]["pos_y"]), 20)
        self.assertTrue(validation["ok"], validation)

    def test_waymo_export_resamples_canonical_trajectory_to_e2ed_waypoints(self) -> None:
        trajectory = [[1.0, 0.0, 0.0, 2.0, 0.0, 1.0], [2.0, 0.0, 0.0, 2.0, 0.0, 1.0]]

        resampled = resample_waymo_e2e_trajectory(trajectory, source_dt_s=0.5)

        self.assertEqual(len(resampled["pos_x"]), 20)
        self.assertAlmostEqual(resampled["pos_x"][0], 0.5)
        self.assertAlmostEqual(resampled["pos_x"][1], 1.0)
        self.assertGreater(resampled["pos_x"][-1], 2.0)
        self.assertEqual(resampled["waypoint_dt_s"], 0.25)

    def test_waymo_submission_json_wraps_predictions_with_required_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "waymo_submission.json"

            count = export_waymo_e2e_submission_json(
                "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl",
                output_path,
                WaymoE2EExportConfig(
                    account_name="starvla@example.com",
                    unique_method_name="starvla_smoke",
                    authors=("StarVLA",),
                    uses_public_model_pretraining=True,
                    public_model_names=("Qwen-compatible smoke",),
                    num_model_parameters="1M",
                ),
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(count, 1)
        self.assertEqual(payload["submission_type"], "E2ED_SUBMISSION")
        self.assertEqual(payload["account_name"], "starvla@example.com")
        self.assertEqual(payload["unique_method_name"], "starvla_smoke")
        self.assertEqual(payload["uses_public_model_pretraining"], True)
        self.assertEqual(payload["num_model_parameters"], "1M")
        self.assertEqual(len(payload["predictions"]), 1)
        self.assertEqual(len(payload["predictions"][0]["trajectory"]["pos_x"]), 20)

    def test_waymo_submission_proto_writer_uses_official_message_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "waymo_submission.bin"
            module = _FakeWaymoSubmissionModule()

            count = export_waymo_e2e_submission_proto(
                "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl",
                output_path,
                WaymoE2EExportConfig(
                    account_name="starvla@example.com",
                    unique_method_name="starvla_proto_smoke",
                    authors=("StarVLA",),
                    num_model_parameters="1M",
                ),
                submission_module=module,
            )
            validation = validate_waymo_e2e_submission_proto(output_path, submission_module=module)
            decoded = module.decode(output_path.read_bytes())

        self.assertEqual(count, 1)
        self.assertTrue(validation["ok"], validation)
        self.assertEqual(decoded["submission_type"], 1)
        self.assertEqual(decoded["unique_method_name"], "starvla_proto_smoke")
        self.assertEqual(decoded["predictions"][0]["frame_name"], "waymo-e2e-scene-1")
        self.assertEqual(len(decoded["predictions"][0]["trajectory"]["pos_x"]), 20)

    def test_waymo_submission_proto_requires_optional_sdk_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir, patch(
            "starVLA.eval.waymo_e2e_export.load_waymo_e2e_submission_module",
            side_effect=RuntimeError("missing waymo sdk"),
        ), self.assertRaises(RuntimeError):
            export_waymo_e2e_submission_proto(
                "examples/WaymoE2E/fixtures/manifest_smoke/manifest.jsonl",
                Path(tmp_dir) / "waymo_submission.bin",
            )

    def test_nuscenes_open_loop_marks_debug_scope(self) -> None:
        metrics = evaluate_nuscenes_open_loop("examples/nuScenes/fixtures/manifest_smoke/manifest.jsonl")

        self.assertEqual(metrics["benchmark"], "nuscenes")
        self.assertTrue(metrics["debug_only"])
        self.assertEqual(metrics["records"], 1)

    def test_bench2drive_manifest_action_schema_smoke(self) -> None:
        result = validate_bench2drive_manifest_actions("examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl")

        self.assertTrue(result["ok"])
        self.assertEqual(result["records"], 1)
        self.assertEqual(result["action_dim"], 6)

    def test_bench2drive_control_export_writes_bounded_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "bench2drive_controls.jsonl"

            count = export_bench2drive_control_jsonl(
                "examples/Bench2Drive/fixtures/manifest_smoke/manifest.jsonl",
                output_path,
                Bench2DriveControlExportConfig(model_name="bench2drive_smoke"),
            )
            rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
            validation = validate_bench2drive_control_jsonl(output_path)

        self.assertEqual(count, 1)
        self.assertTrue(validation["ok"], validation)
        self.assertEqual(rows[0]["format"], "starvla_bench2drive_control_jsonl_v1")
        self.assertEqual(rows[0]["dataset"], "bench2drive")
        self.assertEqual(rows[0]["model_name"], "bench2drive_smoke")
        self.assertIn("route_command", rows[0])
        self.assertLessEqual(abs(rows[0]["control"]["steer"]), 1.0)
        self.assertGreaterEqual(rows[0]["control"]["throttle"], 0.0)
        self.assertGreaterEqual(rows[0]["control"]["brake"], 0.0)


if __name__ == "__main__":
    unittest.main()


class _RepeatedPredictions(list):
    def add(self) -> "_FrameTrajectoryPrediction":
        prediction = _FrameTrajectoryPrediction()
        self.append(prediction)
        return prediction


class _TrajectoryPrediction:
    def __init__(self) -> None:
        self.pos_x: list[float] = []
        self.pos_y: list[float] = []


class _FrameTrajectoryPrediction:
    def __init__(self) -> None:
        self.frame_name = ""
        self.trajectory = _TrajectoryPrediction()


class _FakeChallengeSubmission:
    E2ED_SUBMISSION = 1

    def __init__(self) -> None:
        self.predictions = _RepeatedPredictions()
        self.submission_type = 0
        self.account_name = ""
        self.unique_method_name = ""
        self.authors: list[str] = []
        self.affiliation = ""
        self.description = ""
        self.method_link = ""
        self.uses_public_model_pretraining = False
        self.public_model_names: list[str] = []
        self.num_model_parameters = ""

    def SerializeToString(self) -> bytes:
        return json.dumps(_FakeWaymoSubmissionModule.to_dict(self), sort_keys=True).encode("utf-8")

    def ParseFromString(self, payload: bytes) -> None:
        decoded = json.loads(payload.decode("utf-8"))
        self.submission_type = decoded["submission_type"]
        self.account_name = decoded["account_name"]
        self.unique_method_name = decoded["unique_method_name"]
        self.authors.extend(decoded["authors"])
        self.affiliation = decoded["affiliation"]
        self.description = decoded["description"]
        self.method_link = decoded["method_link"]
        self.uses_public_model_pretraining = decoded["uses_public_model_pretraining"]
        self.public_model_names.extend(decoded["public_model_names"])
        self.num_model_parameters = decoded["num_model_parameters"]
        for row in decoded["predictions"]:
            prediction = self.predictions.add()
            prediction.frame_name = row["frame_name"]
            prediction.trajectory.pos_x.extend(row["trajectory"]["pos_x"])
            prediction.trajectory.pos_y.extend(row["trajectory"]["pos_y"])


class _FakeWaymoSubmissionModule:
    E2EDChallengeSubmission = _FakeChallengeSubmission

    @staticmethod
    def to_dict(submission: _FakeChallengeSubmission) -> dict[str, object]:
        return {
            "submission_type": submission.submission_type,
            "account_name": submission.account_name,
            "unique_method_name": submission.unique_method_name,
            "authors": list(submission.authors),
            "affiliation": submission.affiliation,
            "description": submission.description,
            "method_link": submission.method_link,
            "uses_public_model_pretraining": submission.uses_public_model_pretraining,
            "public_model_names": list(submission.public_model_names),
            "num_model_parameters": submission.num_model_parameters,
            "predictions": [
                {
                    "frame_name": prediction.frame_name,
                    "trajectory": {
                        "pos_x": list(prediction.trajectory.pos_x),
                        "pos_y": list(prediction.trajectory.pos_y),
                    },
                }
                for prediction in submission.predictions
            ],
        }

    def decode(self, payload: bytes) -> dict[str, object]:
        return json.loads(payload.decode("utf-8"))
