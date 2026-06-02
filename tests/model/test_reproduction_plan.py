import unittest
from pathlib import Path

import yaml

from starVLA.reproduction_plan import (
    OFFICIAL_REPRODUCTION,
    REPRODUCTION_PLAN,
    SMOKE_OR_COMPATIBILITY,
    framework_names,
    markdown_table,
)


class ReproductionPlanTest(unittest.TestCase):
    def test_every_key_algorithm_has_reviewable_metadata(self) -> None:
        expected = {
            "DrivingPDMPlanner",
            "DrivingTransFuserPlanner",
            "QwenDrivingTrajectory",
            "OpenDriveVLACompat",
            "AutoVLACompat",
            "AutoDriveR2Compat",
            "EvoDriveVLACompat",
            "FSDriveCompat",
            "KnowValCompat",
            "SennaCompat",
            "ImpromptuVLACompat",
            "ChainFlowVLACompat",
            "DiffusionLTFPlanner",
            "UniDriveVLACompat",
            "SimLingoCompat",
            "OneVLCompat",
            "ReCogDriveCompat",
            "MindDriveCompat",
            "OrionCompat",
            "WiseADCompat",
            "LaSTVLACompat",
            "DriveWorldVLACompat",
            "UniWorldVLACompat",
            "CoWorldVLACompat",
            "DriveVLAW0Compat",
            "VGGDriveCompat",
            "VLAWorldCompat",
            "ExploreVLACompat",
            "LVDriveCompat",
            "AlpamayoReasoningCompat",
            "ReasoningVLACompat",
            "MindVLAU1Compat",
            "SAMoEVLACompat",
            "AutoMoTCompat",
            "LatentVLACompat",
            "StyleVLACompat",
            "SparseOccVLACompat",
            "ResWorldCompat",
            "VectorWorldCompat",
            "WorldDriveCompat",
            "SNGVLACompat",
            "ELFVLACompat",
            "VECTORDriveCompat",
            "DriveMoECompat",
            "WAMFlowPlanner",
            "WAMDiffPlanner",
            "CoReVLACompat",
            "ColaVLACompat",
            "OpenREADCompat",
            "AlphaDriveCompat",
            "ReflectDriveCompat",
            "DriveLaWCompat",
            "DriveMRPCompat",
            "WorldSplatCompat",
            "GenesisWorldModelCompat",
            "DGGTCompat",
            "DrivePICompat",
            "GenieDriveCompat",
            "World4DriveCompat",
            "DriveJEPAPlanner",
            "LiDriveVLMCompat",
            "LightVLACompat",
            "CoWVLACompat",
            "LiReconDreamerCompat",
            "LiDriveDreamer4DCompat",
            "LiGaussianADCompat",
            "LiGeoDriveCompat",
            "StateTransformerPlanner",
            "DeepSightCompat",
            "GSDriveCompat",
            "OneDriveCompat",
            "AutoDriveP3Compat",
            "DriveMyWayCompat",
            "DynFlowDriveCompat",
            "MindDriverCompat",
            "MeanFuserCompat",
            "DoScenesVLMPlanningCompat",
            "HermesV2Compat",
            "R3DPACompat",
            "SimScalePlanner",
            "RAD2Compat",
            "DVGT2Compat",
        }

        self.assertEqual(set(framework_names()), expected)

        for entry in REPRODUCTION_PLAN:
            with self.subTest(framework_name=entry.framework_name):
                self.assertTrue(entry.family)
                self.assertTrue(entry.adapter)
                self.assertTrue(entry.dataset)
                self.assertTrue(entry.upstream_reference_url.startswith("https://"))
                self.assertIn(entry.claim_level, {SMOKE_OR_COMPATIBILITY, OFFICIAL_REPRODUCTION})
                self.assertTrue(entry.public_metric_gate)
                self.assertTrue(entry.next_evidence)
                self.assertTrue(Path(entry.smoke_config).exists())

    def test_smoke_configs_match_plan_and_use_manifest_dataset(self) -> None:
        for entry in REPRODUCTION_PLAN:
            with self.subTest(framework_name=entry.framework_name):
                payload = yaml.safe_load(Path(entry.smoke_config).read_text(encoding="utf-8"))
                vla_data = payload["datasets"]["vla_data"]
                dataset_py = payload.get("dataset_py") or vla_data.get("dataset_py")

                self.assertEqual(payload["framework"]["name"], entry.framework_name)
                self.assertEqual(dataset_py, "manifest_dataset")
                self.assertEqual(vla_data["manifest_path"], entry.manifest_path)
                self.assertEqual(vla_data["window_root"], entry.window_root)

    def test_current_entries_do_not_overclaim_official_reproduction(self) -> None:
        for entry in REPRODUCTION_PLAN:
            with self.subTest(framework_name=entry.framework_name):
                if entry.claim_level == OFFICIAL_REPRODUCTION:
                    self.assertTrue(entry.official_metric_name)
                    self.assertTrue(entry.official_metric_command)
                else:
                    self.assertIsNone(entry.official_metric_name)
                    self.assertIsNone(entry.official_metric_command)

    def test_markdown_table_contains_review_fields(self) -> None:
        table = markdown_table(REPRODUCTION_PLAN)

        self.assertIn("Framework", table)
        self.assertIn("Claim Level", table)
        self.assertIn("Next Evidence", table)
        for framework_name in framework_names():
            self.assertIn(framework_name, table)


if __name__ == "__main__":
    unittest.main()
