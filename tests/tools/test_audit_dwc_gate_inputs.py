import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.audit_dwc_gate_inputs import (
    audit_dwc_gate_inputs,
    audit_navsim_inputs,
    audit_p2_py123d_inputs,
    audit_waymo_e2e_inputs,
    locate_p2_candidate_roots,
    main,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


class AuditDwcGateInputsTest(unittest.TestCase):
    def test_waymo_audit_marks_test_only_root_not_trainable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "waymo"
            _touch(root / "test_202504211836-202504220845.tfrecord-00000-of-00266")
            _touch(root / "val_sequence_name_to_scenario_cluster.json")

            audit = audit_waymo_e2e_inputs(root, installed_modules={"google.protobuf"})

        self.assertTrue(audit["exists"])
        self.assertEqual(audit["tfrecord_counts"]["test"], 1)
        self.assertEqual(audit["tfrecord_counts"]["train"], 0)
        self.assertFalse(audit["trainability_ready"])
        self.assertIn("missing_train_or_val_tfrecords", audit["issues"])
        self.assertIn("missing_waymo_open_dataset", audit["issues"])
        self.assertIn("missing_waymo_e2e_proto", audit["issues"])

    def test_waymo_audit_marks_nested_train_val_root_trainable_with_e2e_proto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "waymo"
            _touch(root / "syp115_waymo_e2e" / "training_202504031202.tfrecord-00000-of-00263")
            _touch(root / "syp115_waymo_e2e" / "val_202504211843.tfrecord-00000-of-00093")

            audit = audit_waymo_e2e_inputs(
                root,
                installed_modules={
                    "google.protobuf",
                    "waymo_open_dataset",
                    "waymo_open_dataset.protos.end_to_end_driving_data_pb2",
                },
            )

        self.assertEqual(audit["tfrecord_counts"]["train"], 1)
        self.assertEqual(audit["tfrecord_counts"]["val"], 1)
        self.assertTrue(audit["trainability_ready"])
        self.assertFalse(audit["official_sdk_ready"])
        self.assertEqual(audit["issues"], [])
        self.assertEqual(audit["official_sdk_issues"], ["missing_tensorflow"])

    def test_navsim_audit_distinguishes_package_root_from_extracted_eval_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            package_root = Path(tmp_dir) / "openscene_hf"
            extracted_root = Path(tmp_dir) / "openscene_extracted"
            devkit_root = Path(tmp_dir) / "navsim_devkit"
            metric_cache = Path(tmp_dir) / "metric_cache"
            _touch(package_root / "navsim-v2" / "navsim_v2.2_warmup_two_stage.tar.gz")
            _touch(devkit_root / "navsim" / "planning" / "script" / "run_pdm_score.py")

            package_only = audit_navsim_inputs(
                dataset_root=package_root,
                package_root=package_root,
                devkit_root=devkit_root,
                metric_cache=metric_cache,
            )

            _touch(extracted_root / "navsim_logs" / "test" / "log.pkl")
            _touch(extracted_root / "sensor_blobs" / "test" / "frame.jpg")
            _touch(extracted_root / "navhard_two_stage" / "sensor_blobs" / "frame.jpg")
            _touch(extracted_root / "navhard_two_stage" / "synthetic_scene_pickles" / "scene.pkl")
            _touch(metric_cache / "metadata" / "metadata.csv")
            extracted = audit_navsim_inputs(
                dataset_root=extracted_root,
                package_root=package_root,
                devkit_root=devkit_root,
                metric_cache=metric_cache,
            )

        self.assertTrue(package_only["package_root"]["has_archives"])
        self.assertFalse(package_only["official_eval_ready"])
        self.assertIn("missing_extracted_navsim_logs", package_only["issues"])
        self.assertTrue(extracted["official_eval_ready"])
        self.assertEqual(extracted["issues"], [])

    def test_navsim_audit_accepts_prefixed_openscene_extracted_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_root = root / "auto_p0_navsim"
            devkit_root = root / "navsim_devkit"
            metric_cache = root / "metric_cache"
            _touch(dataset_root / "trainval_navsim_logs" / "trainval" / "log.pkl")
            _touch(dataset_root / "test_sensor_blobs" / "test" / "frame.jpg")
            _touch(dataset_root / "navhard_two_stage" / "sensor_blobs" / "frame.jpg")
            _touch(dataset_root / "navhard_two_stage" / "synthetic_scene_pickles" / "scene.pkl")
            _touch(devkit_root / "navsim" / "planning" / "script" / "run_pdm_score.py")
            _touch(metric_cache / "metadata" / "metadata.csv")

            audit = audit_navsim_inputs(
                dataset_root=dataset_root,
                package_root=None,
                devkit_root=devkit_root,
                metric_cache=metric_cache,
            )

        self.assertTrue(audit["extracted_layout"]["trainval_navsim_logs"])
        self.assertTrue(audit["extracted_layout"]["test_sensor_blobs"])
        self.assertTrue(audit["official_eval_ready"])
        self.assertEqual(audit["issues"], [])

    def test_combined_audit_uses_env_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            env = {
                "DWC_WAYMO_E2E_ROOT": str(root / "waymo"),
                "DWC_OPENSCENE_ROOT": str(root / "openscene"),
                "DWC_OPENSCENE_PACKAGE_ROOT": str(root / "packages"),
                "NAVSIM_DEVKIT_ROOT": str(root / "navsim_devkit"),
                "NAVSIM_METRIC_CACHE": str(root / "metric_cache"),
            }
            _touch(root / "waymo" / "test_sample.tfrecord-00000-of-00001")

            audit = audit_dwc_gate_inputs(env=env, installed_modules=set())

        self.assertEqual(set(audit["gates"]), {"navsim", "p2_py123d", "waymo_e2e"})
        self.assertFalse(audit["gates"]["waymo_e2e"]["trainability_ready"])
        self.assertFalse(audit["gates"]["navsim"]["official_eval_ready"])

    def test_p2_audit_reports_roots_and_py123d_conversion_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            av2_root = root / "av2"
            nuplan_root = root / "nuplan"
            _touch(av2_root / "sensor" / "train" / "log-1" / "sample.json")
            _touch(nuplan_root / "db" / "mini.db")

            audit = audit_p2_py123d_inputs(
                {
                    "DWC_AV2_ROOT": str(av2_root),
                    "DWC_NUPLAN_ROOT": str(nuplan_root),
                    "PY123D_PYTHON": "/opt/py123d/bin/python",
                },
                installed_modules=set(),
            )

        self.assertTrue(audit["py123d_python_configured"])
        self.assertFalse(audit["py123d_current_python"])
        self.assertTrue(audit["conversion_environment_ready"])
        self.assertTrue(audit["datasets"]["argoverse2"]["exists"])
        self.assertEqual(audit["datasets"]["argoverse2"]["sample_entries"], ["sensor"])
        self.assertTrue(audit["datasets"]["nuplan"]["exists"])
        self.assertFalse(audit["datasets"]["kitti360"]["exists"])
        self.assertFalse(audit["all_dataset_roots_ready"])
        self.assertEqual(audit["ready_datasets"], ["argoverse2", "nuplan"])
        self.assertEqual(audit["missing_datasets"], ["kitti360", "pandaset"])
        self.assertIn("missing_p2_dataset_roots", audit["issues"])
        self.assertTrue(audit["trainability_ready"])

    def test_p2_locator_classifies_standard_and_nonstandard_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            public = root / "public_datasets"
            empty_av2 = public / "av2"
            standard_av2 = public / "argoverse2_sensor"
            fallback_kitti = public / "kitti360_sample"
            standard_kitti = public / "kitti360_raw"
            empty_av2.mkdir(parents=True)
            _touch(standard_av2 / "sensor" / "train" / "log-1" / "sample.json")
            _touch(fallback_kitti / "data" / "test.parquet")
            for name in ("data_2d_raw", "data_3d_raw", "data_poses", "calibration"):
                (standard_kitti / name).mkdir(parents=True)

            candidates = locate_p2_candidate_roots([public], max_depth=2)
            audit = audit_p2_py123d_inputs(
                {"PY123D_PYTHON": "/opt/py123d/bin/python"},
                installed_modules=set(),
                candidate_search_roots=[public],
                candidate_max_depth=2,
            )

        av2_statuses = {row["path"]: row["status"] for row in candidates["argoverse2"]}
        kitti_statuses = {row["path"]: row["status"] for row in candidates["kitti360"]}
        self.assertEqual(av2_statuses[str(standard_av2)], "standard_root")
        self.assertEqual(av2_statuses[str(empty_av2)], "candidate_non_standard")
        self.assertEqual(kitti_statuses[str(standard_kitti)], "standard_root")
        self.assertEqual(kitti_statuses[str(fallback_kitti)], "candidate_non_standard")
        self.assertIn("candidate_roots", audit)
        self.assertIn("candidate_summary", audit)
        self.assertTrue(audit["candidate_roots"]["argoverse2"])
        self.assertTrue(audit["candidate_roots"]["kitti360"])
        self.assertTrue(audit["candidate_summary"]["argoverse2"]["standard_root_found"])
        self.assertTrue(audit["candidate_summary"]["kitti360"]["standard_root_found"])
        self.assertEqual(audit["candidate_summary"]["kitti360"]["trajectory_action_ready_candidates"], 1)

    def test_p2_locator_marks_pretraining_only_candidates_without_trainability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            public = root / "public_datasets"
            av2_vqa = public / "argoverse_hf_unstructed" / "argoverse"
            kitti_parquet = public / "kitti360_fallback" / "kitti360_sample"
            kitti_gs = public / "kitti360_fallback" / "kitti_360_subset_chunk_gs_preprocessed"
            _touch(av2_vqa / "argoverse_train_shard_0000.tar")
            _touch(kitti_parquet / "data" / "test-00000-of-00001.parquet")
            _touch(kitti_gs / "test" / "2013_05_28_drive_0000_sync" / "coord.npy")

            candidates = locate_p2_candidate_roots([public], max_depth=4)

        av2 = {Path(row["path"]).name: row for row in candidates["argoverse2"]}
        kitti = {Path(row["path"]).name: row for row in candidates["kitti360"]}
        self.assertEqual(av2["argoverse"]["status"], "candidate_non_standard")
        self.assertEqual(av2["argoverse"]["candidate_kind"], "vqa_image_archive")
        self.assertEqual(av2["argoverse"]["trainability_scope"], "pretraining_only")
        self.assertFalse(av2["argoverse"]["trajectory_action_ready"])
        self.assertIn("trajectory_action_labels_missing", av2["argoverse"]["issues"])
        self.assertEqual(kitti["kitti360_sample"]["candidate_kind"], "pointcloud_segmentation_pretraining")
        self.assertEqual(kitti["kitti360_sample"]["trainability_scope"], "pretraining_only")
        kitti_gs_row = kitti["kitti_360_subset_chunk_gs_preprocessed"]
        self.assertEqual(kitti_gs_row["candidate_kind"], "preprocessed_world_model_features")
        self.assertFalse(kitti_gs_row["trajectory_action_ready"])

    def test_p2_audit_summarizes_nonstandard_candidates_as_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            public = root / "public_datasets"
            av2_vqa = public / "argoverse_hf_unstructed" / "argoverse"
            kitti_gs = public / "kitti360_fallback" / "kitti_360_subset_chunk_gs_preprocessed"
            _touch(av2_vqa / "argoverse_train_shard_0000.tar")
            _touch(kitti_gs / "test" / "2013_05_28_drive_0000_sync" / "coord.npy")

            audit = audit_p2_py123d_inputs(
                {"PY123D_PYTHON": "/opt/py123d/bin/python"},
                installed_modules=set(),
                candidate_search_roots=[public],
                candidate_max_depth=4,
            )

        av2_summary = audit["candidate_summary"]["argoverse2"]
        kitti_summary = audit["candidate_summary"]["kitti360"]
        self.assertFalse(av2_summary["standard_root_found"])
        self.assertFalse(kitti_summary["standard_root_found"])
        self.assertEqual(
            av2_summary["blocked_reason"],
            "only_pretraining_or_nonstandard_candidates_found",
        )
        self.assertEqual(
            kitti_summary["blocked_reason"],
            "only_pretraining_or_nonstandard_candidates_found",
        )
        self.assertEqual(kitti_summary["pretraining_only_candidates"], 2)

    def test_cli_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output = root / "audit.json"
            waymo = root / "waymo"
            _touch(waymo / "test_sample.tfrecord-00000-of-00001")

            exit_code = main(
                [
                    "--waymo-root",
                    str(waymo),
                    "--candidate-search-root",
                    str(root),
                    "--output",
                    str(output),
                ]
            )
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertIn("waymo_e2e", payload["gates"])
        self.assertIn("p2_py123d", payload["gates"])


if __name__ == "__main__":
    unittest.main()
