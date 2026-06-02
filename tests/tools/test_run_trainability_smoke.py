import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.build_p2_pretraining_manifest import build_p2_pretraining_manifest
from starVLA.tools.run_trainability_smoke import (
    all_public_trainability_cases,
    default_trainability_cases,
    main,
    p2_pretraining_cases,
    run_trainability_smoke,
)


class RunTrainabilitySmokeTest(unittest.TestCase):
    def test_default_cases_cover_current_p0_p1_algorithm_matrix(self) -> None:
        cases = {case.case_id: case for case in default_trainability_cases()}

        self.assertEqual(
            tuple(cases),
            ("navsim_fixture", "nuscenes_fixture", "waymo_e2e_fixture", "bench2drive_fixture"),
        )
        self.assertIn("DrivingPDMPlanner", cases["navsim_fixture"].frameworks)
        self.assertIn("AlpamayoReasoningCompat", cases["navsim_fixture"].frameworks)
        self.assertIn("ExploreVLACompat", cases["navsim_fixture"].frameworks)
        self.assertIn("ReasoningVLACompat", cases["navsim_fixture"].frameworks)
        self.assertIn("SimScalePlanner", cases["navsim_fixture"].frameworks)
        self.assertIn("DVGT2Compat", cases["navsim_fixture"].frameworks)
        self.assertIn("CoWVLACompat", cases["navsim_fixture"].frameworks)
        self.assertIn("QwenDrivingTrajectory", cases["nuscenes_fixture"].frameworks)
        self.assertIn("AutoVLACompat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("AutoDriveR2Compat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("FSDriveCompat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("KnowValCompat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("SennaCompat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("World4DriveCompat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("DriveJEPAPlanner", cases["nuscenes_fixture"].frameworks)
        self.assertIn("RAD2Compat", cases["nuscenes_fixture"].frameworks)
        self.assertIn("DiffusionLTFPlanner", cases["waymo_e2e_fixture"].frameworks)
        self.assertIn("UniDriveVLACompat", cases["bench2drive_fixture"].frameworks)
        self.assertIn("OrionCompat", cases["bench2drive_fixture"].frameworks)
        self.assertIn("WiseADCompat", cases["bench2drive_fixture"].frameworks)

    def test_all_public_cases_cover_every_reproduction_plan_framework(self) -> None:
        planned = {entry.framework_name for entry in REPRODUCTION_PLAN}
        covered = {framework for case in all_public_trainability_cases() for framework in case.frameworks}

        self.assertFalse(planned - covered)

    def test_all_public_cases_include_p2_dataset_fixtures(self) -> None:
        cases = {case.case_id: case for case in all_public_trainability_cases()}

        self.assertEqual(
            tuple(cases),
            (
                "navsim_fixture",
                "nuscenes_fixture",
                "waymo_e2e_fixture",
                "bench2drive_fixture",
                "argoverse2_fixture",
                "nuplan_fixture",
                "kitti360_fixture",
                "pandaset_fixture",
            ),
        )
        for case_id in ("argoverse2_fixture", "nuplan_fixture", "kitti360_fixture", "pandaset_fixture"):
            with self.subTest(case_id=case_id):
                self.assertIn("DrivingTrajectorySmoke", cases[case_id].frameworks)
                self.assertIn("DriveWorldVLACompat", cases[case_id].frameworks)
        self.assertIn("DriveMRPCompat", cases["nuplan_fixture"].frameworks)

    def test_p2_pretraining_cases_are_separate_from_trajectory_action_gates(self) -> None:
        cases = {case.case_id: case for case in p2_pretraining_cases()}

        self.assertEqual(tuple(cases), ("argoverse2_pretraining", "kitti360_pretraining"))
        for case in cases.values():
            with self.subTest(case_id=case.case_id):
                self.assertEqual(case.frameworks, ("DrivingPretrainingSmoke",))

    def test_run_trainability_smoke_records_loss_backward_and_parameter_update(self) -> None:
        case = default_trainability_cases()[0].with_frameworks(("DrivingPDMPlanner",))

        payload = run_trainability_smoke((case,), devices=("cpu",), learning_rate=1e-3)
        row = payload["rows"][0]

        self.assertEqual(payload["status"], "pass")
        self.assertEqual(row["case_id"], "navsim_fixture")
        self.assertEqual(row["framework"], "DrivingPDMPlanner")
        self.assertEqual(row["device"], "cpu")
        self.assertEqual(row["status"], "pass")
        self.assertTrue(row["finite"])
        self.assertTrue(row["backward_ok"])
        self.assertGreater(row["parameter_delta"], 0.0)

    def test_cli_writes_selected_public_trainability_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "trainability_smoke.json"

            exit_code = main(
                [
                    "--case",
                    "waymo_e2e_fixture",
                    "--framework",
                    "DiffusionLTFPlanner",
                    "--device",
                    "cpu",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["rows"][0]["case_id"], "waymo_e2e_fixture")
        self.assertEqual(payload["rows"][0]["framework"], "DiffusionLTFPlanner")

    def test_cli_explicit_device_does_not_append_auto_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "trainability_smoke.json"
            captured: dict[str, object] = {}

            def fake_run_trainability_smoke(cases, *, devices, **kwargs):
                del cases, kwargs
                captured["devices"] = devices
                return {
                    "format": "starvla_trainability_smoke_v1",
                    "status": "pass",
                    "devices": list(devices),
                    "rows": [],
                    "summary": {"cases": 0, "framework_device_rows": 0, "passed": 0, "failed": 0},
                }

            with patch(
                "starVLA.tools.run_trainability_smoke.run_trainability_smoke",
                fake_run_trainability_smoke,
            ):
                exit_code = main(["--device", "cpu", "--output", str(output_path)])

        self.assertEqual(exit_code, 0)
        self.assertEqual(captured["devices"], ["cpu"])

    def test_cli_include_p2_runs_selected_p2_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "p2_trainability_smoke.json"

            exit_code = main(
                [
                    "--include-p2",
                    "--case",
                    "argoverse2_fixture",
                    "--framework",
                    "DriveWorldVLACompat",
                    "--device",
                    "cpu",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["rows"][0]["case_id"], "argoverse2_fixture")
        self.assertEqual(payload["rows"][0]["framework"], "DriveWorldVLACompat")

    def test_cli_include_p2_pretraining_runs_selected_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            candidate = root / "kitti_360_subset_chunk_gs_preprocessed"
            feature = candidate / "coord.npy"
            feature.parent.mkdir(parents=True)
            np.save(feature, np.arange(6, dtype=np.float32).reshape(2, 3))
            manifest_root = root / "manifest"
            build_p2_pretraining_manifest(
                dataset="kitti360",
                candidate_root=candidate,
                output_dir=manifest_root,
                overwrite=True,
            )
            output_path = root / "p2_pretraining_trainability_smoke.json"

            exit_code = main(
                [
                    "--include-p2-pretraining",
                    "--case",
                    "kitti360_pretraining",
                    "--framework",
                    "DrivingPretrainingSmoke",
                    "--device",
                    "cpu",
                    "--kitti360-pretraining-manifest",
                    str(manifest_root / "manifest.jsonl"),
                    "--kitti360-pretraining-root",
                    str(manifest_root),
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["rows"][0]["case_id"], "kitti360_pretraining")
        self.assertEqual(payload["rows"][0]["framework"], "DrivingPretrainingSmoke")
        self.assertEqual(payload["rows"][0]["trainability_scope"], "pretraining_only")


if __name__ == "__main__":
    unittest.main()
