import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from starVLA.algorithm_execution_plan import covered_framework_names
from starVLA.dataloader import build_dataloader
from starVLA.model.framework import base_framework as base_framework_module
from starVLA.model.framework.base_framework import build_framework

ALGORITHM_CASES = (
    ("DrivingPDMPlanner", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("DrivingTransFuserPlanner", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("QwenDrivingTrajectory", "examples/nuScenes/fixtures/manifest_smoke"),
    ("OpenDriveVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("AutoVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("AutoDriveR2Compat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("EvoDriveVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("FSDriveCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("KnowValCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("SennaCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("ImpromptuVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("ChainFlowVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("DiffusionLTFPlanner", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("UniDriveVLACompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("SimLingoCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("OneVLCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("ReCogDriveCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("MindDriveCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("OrionCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("WiseADCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("LaSTVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("DriveWorldVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("UniWorldVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("CoWorldVLACompat", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("DriveVLAW0Compat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("VGGDriveCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("VLAWorldCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("ExploreVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("LVDriveCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("AlpamayoReasoningCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("ReasoningVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("MindVLAU1Compat", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("SAMoEVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("AutoMoTCompat", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("LatentVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("StyleVLACompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("SparseOccVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("ResWorldCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("VectorWorldCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("WorldDriveCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("SNGVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("ELFVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("VECTORDriveCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("DriveMoECompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("WAMFlowPlanner", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("WAMDiffPlanner", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("CoReVLACompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("ColaVLACompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("OpenREADCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("AlphaDriveCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("ReflectDriveCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("DriveLaWCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("DriveMRPCompat", "examples/nuPlan/fixtures/manifest_smoke"),
    ("WorldSplatCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("GenesisWorldModelCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("DGGTCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("DrivePICompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("GenieDriveCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("DeepSightCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("GSDriveCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("OneDriveCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("AutoDriveP3Compat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("DriveMyWayCompat", "examples/Bench2Drive/fixtures/manifest_smoke"),
    ("DynFlowDriveCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("MindDriverCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("MeanFuserCompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("CoWVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("DoScenesVLMPlanningCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("HermesV2Compat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("R3DPACompat", "examples/KITTI360/fixtures/manifest_smoke"),
    ("World4DriveCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("DriveJEPAPlanner", "examples/nuScenes/fixtures/manifest_smoke"),
    ("SimScalePlanner", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("RAD2Compat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("DVGT2Compat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("LiDriveVLMCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("LightVLACompat", "examples/NAVSIM/fixtures/manifest_smoke"),
    ("LiReconDreamerCompat", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("LiDriveDreamer4DCompat", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("LiGaussianADCompat", "examples/nuScenes/fixtures/manifest_smoke"),
    ("LiGeoDriveCompat", "examples/WaymoE2E/fixtures/manifest_smoke"),
    ("StateTransformerPlanner", "examples/nuPlan/fixtures/manifest_smoke"),
)

CONFIG_CASES = (
    ("DrivingPDMPlanner", "examples/NAVSIM/train_files/pdm_style_smoke.yaml"),
    ("DrivingTransFuserPlanner", "examples/NAVSIM/train_files/transfuser_style_smoke.yaml"),
    ("QwenDrivingTrajectory", "examples/nuScenes/train_files/qwen_driving_trajectory_smoke.yaml"),
    ("OpenDriveVLACompat", "examples/nuScenes/train_files/opendrive_vla_compat_smoke.yaml"),
    ("AutoVLACompat", "examples/nuScenes/train_files/autovla_compat_smoke.yaml"),
    ("AutoDriveR2Compat", "examples/nuScenes/train_files/autodrive_r2_compat_smoke.yaml"),
    ("EvoDriveVLACompat", "examples/nuScenes/train_files/evolvedrive_vla_compat_smoke.yaml"),
    ("FSDriveCompat", "examples/nuScenes/train_files/fsdrive_compat_smoke.yaml"),
    ("KnowValCompat", "examples/nuScenes/train_files/knowval_compat_smoke.yaml"),
    ("SennaCompat", "examples/nuScenes/train_files/senna_compat_smoke.yaml"),
    ("ImpromptuVLACompat", "examples/nuScenes/train_files/impromptu_vla_compat_smoke.yaml"),
    ("ChainFlowVLACompat", "examples/nuScenes/train_files/chainflow_vla_compat_smoke.yaml"),
    ("DiffusionLTFPlanner", "examples/WaymoE2E/train_files/diffusion_ltf_smoke.yaml"),
    ("UniDriveVLACompat", "examples/Bench2Drive/train_files/unidrive_vla_compat_smoke.yaml"),
    ("SimLingoCompat", "examples/Bench2Drive/train_files/simlingo_compat_smoke.yaml"),
    ("OneVLCompat", "examples/NAVSIM/train_files/onevl_compat_smoke.yaml"),
    ("ReCogDriveCompat", "examples/NAVSIM/train_files/recogdrive_compat_smoke.yaml"),
    ("MindDriveCompat", "examples/Bench2Drive/train_files/minddrive_compat_smoke.yaml"),
    ("OrionCompat", "examples/Bench2Drive/train_files/orion_compat_smoke.yaml"),
    ("WiseADCompat", "examples/Bench2Drive/train_files/wisead_compat_smoke.yaml"),
    ("LaSTVLACompat", "examples/NAVSIM/train_files/last_vla_compat_smoke.yaml"),
    ("DriveWorldVLACompat", "examples/nuScenes/train_files/driveworld_vla_compat_smoke.yaml"),
    ("UniWorldVLACompat", "examples/NAVSIM/train_files/uniworld_vla_compat_smoke.yaml"),
    ("CoWorldVLACompat", "examples/WaymoE2E/train_files/coworld_vla_compat_smoke.yaml"),
    ("DriveVLAW0Compat", "examples/NAVSIM/train_files/drivevla_w0_compat_smoke.yaml"),
    ("VGGDriveCompat", "examples/NAVSIM/train_files/vggdrive_compat_smoke.yaml"),
    ("VLAWorldCompat", "examples/Bench2Drive/train_files/vlaworld_compat_smoke.yaml"),
    ("ExploreVLACompat", "examples/NAVSIM/train_files/explorevla_compat_smoke.yaml"),
    ("LVDriveCompat", "examples/Bench2Drive/train_files/lvdrive_compat_smoke.yaml"),
    ("AlpamayoReasoningCompat", "examples/NAVSIM/train_files/alpamayo_reasoning_compat_smoke.yaml"),
    ("ReasoningVLACompat", "examples/NAVSIM/train_files/reasoning_vla_compat_smoke.yaml"),
    ("MindVLAU1Compat", "examples/WaymoE2E/train_files/mindvla_u1_compat_smoke.yaml"),
    ("SAMoEVLACompat", "examples/nuScenes/train_files/samoe_vla_compat_smoke.yaml"),
    ("AutoMoTCompat", "examples/WaymoE2E/train_files/automot_compat_smoke.yaml"),
    ("LatentVLACompat", "examples/nuScenes/train_files/latent_vla_compat_smoke.yaml"),
    ("StyleVLACompat", "examples/Bench2Drive/train_files/style_vla_compat_smoke.yaml"),
    ("SparseOccVLACompat", "examples/nuScenes/train_files/sparseoccvla_compat_smoke.yaml"),
    ("ResWorldCompat", "examples/nuScenes/train_files/resworld_compat_smoke.yaml"),
    ("VectorWorldCompat", "examples/NAVSIM/train_files/vectorworld_compat_smoke.yaml"),
    ("WorldDriveCompat", "examples/nuScenes/train_files/worlddrive_compat_smoke.yaml"),
    ("SNGVLACompat", "examples/NAVSIM/train_files/sng_vla_compat_smoke.yaml"),
    ("ELFVLACompat", "examples/NAVSIM/train_files/elf_vla_compat_smoke.yaml"),
    ("VECTORDriveCompat", "examples/Bench2Drive/train_files/vector_drive_compat_smoke.yaml"),
    ("DriveMoECompat", "examples/Bench2Drive/train_files/drivemoe_compat_smoke.yaml"),
    ("WAMFlowPlanner", "examples/NAVSIM/train_files/wam_flow_planner_smoke.yaml"),
    ("WAMDiffPlanner", "examples/NAVSIM/train_files/wam_diff_planner_smoke.yaml"),
    ("CoReVLACompat", "examples/Bench2Drive/train_files/corevla_compat_smoke.yaml"),
    ("ColaVLACompat", "examples/nuScenes/train_files/colavla_compat_smoke.yaml"),
    ("OpenREADCompat", "examples/nuScenes/train_files/openread_compat_smoke.yaml"),
    ("AlphaDriveCompat", "examples/nuScenes/train_files/alphadrive_compat_smoke.yaml"),
    ("ReflectDriveCompat", "examples/NAVSIM/train_files/reflectdrive_compat_smoke.yaml"),
    ("DriveLaWCompat", "examples/NAVSIM/train_files/drivelaw_compat_smoke.yaml"),
    ("DriveMRPCompat", "examples/nuPlan/train_files/drivemrp_compat_smoke.yaml"),
    ("WorldSplatCompat", "examples/nuScenes/train_files/worldsplat_compat_smoke.yaml"),
    ("GenesisWorldModelCompat", "examples/nuScenes/train_files/genesis_world_model_compat_smoke.yaml"),
    ("DGGTCompat", "examples/nuScenes/train_files/dggt_compat_smoke.yaml"),
    ("DrivePICompat", "examples/nuScenes/train_files/drivepi_compat_smoke.yaml"),
    ("GenieDriveCompat", "examples/nuScenes/train_files/geniedrive_compat_smoke.yaml"),
    ("DeepSightCompat", "examples/Bench2Drive/train_files/deepsight_compat_smoke.yaml"),
    ("GSDriveCompat", "examples/nuScenes/train_files/gsdrive_compat_smoke.yaml"),
    ("OneDriveCompat", "examples/NAVSIM/train_files/onedrive_compat_smoke.yaml"),
    ("AutoDriveP3Compat", "examples/NAVSIM/train_files/autodrive_p3_compat_smoke.yaml"),
    ("DriveMyWayCompat", "examples/Bench2Drive/train_files/drive_my_way_compat_smoke.yaml"),
    ("DynFlowDriveCompat", "examples/NAVSIM/train_files/dynflowdrive_compat_smoke.yaml"),
    ("MindDriverCompat", "examples/nuScenes/train_files/minddriver_compat_smoke.yaml"),
    ("MeanFuserCompat", "examples/NAVSIM/train_files/meanfuser_compat_smoke.yaml"),
    ("CoWVLACompat", "examples/NAVSIM/train_files/cowvla_compat_smoke.yaml"),
    ("DoScenesVLMPlanningCompat", "examples/nuScenes/train_files/doscenes_vlm_planning_compat_smoke.yaml"),
    ("HermesV2Compat", "examples/nuScenes/train_files/hermesv2_compat_smoke.yaml"),
    ("R3DPACompat", "examples/KITTI360/train_files/r3dpa_compat_smoke.yaml"),
    ("World4DriveCompat", "examples/nuScenes/train_files/world4drive_compat_smoke.yaml"),
    ("DriveJEPAPlanner", "examples/nuScenes/train_files/drive_jepa_planner_smoke.yaml"),
    ("SimScalePlanner", "examples/NAVSIM/train_files/simscale_planner_smoke.yaml"),
    ("RAD2Compat", "examples/nuScenes/train_files/rad2_compat_smoke.yaml"),
    ("DVGT2Compat", "examples/NAVSIM/train_files/dvgt2_compat_smoke.yaml"),
    ("LiDriveVLMCompat", "examples/nuScenes/train_files/li_drivevlm_compat_smoke.yaml"),
    ("LightVLACompat", "examples/NAVSIM/train_files/lightvla_compat_smoke.yaml"),
    ("LiReconDreamerCompat", "examples/WaymoE2E/train_files/li_recondreamer_compat_smoke.yaml"),
    ("LiDriveDreamer4DCompat", "examples/WaymoE2E/train_files/li_drivedreamer4d_compat_smoke.yaml"),
    ("LiGaussianADCompat", "examples/nuScenes/train_files/li_gaussianad_compat_smoke.yaml"),
    ("LiGeoDriveCompat", "examples/WaymoE2E/train_files/li_geodrive_compat_smoke.yaml"),
    ("StateTransformerPlanner", "examples/nuPlan/train_files/statetransformer_planner_smoke.yaml"),
)


def make_cfg(framework_name: str, fixture_root: str) -> SimpleNamespace:
    return SimpleNamespace(
        framework=SimpleNamespace(
            name=framework_name,
            action_horizon=3,
            action_dim=6,
            context_dim=16,
            camera_size=(8, 8),
        ),
        datasets=SimpleNamespace(
            vla_data=SimpleNamespace(
                manifest_path=f"{fixture_root}/manifest.jsonl",
                window_root=fixture_root,
                image_size=(8, 8),
                include_state=True,
                per_device_batch_size=1,
                num_workers=0,
            )
        ),
    )


class DrivingAlgorithmRegistryTest(unittest.TestCase):
    def test_algorithm_execution_queue_frameworks_have_registry_smoke_coverage(self) -> None:
        self.assertEqual(
            set(covered_framework_names()),
            {framework_name for framework_name, _ in ALGORITHM_CASES},
        )

    def test_native_driving_lazy_map_covers_algorithm_smokes(self) -> None:
        expected = {"DrivingPretrainingSmoke", *{framework_name for framework_name, _ in ALGORITHM_CASES}}
        missing = expected - set(base_framework_module._NATIVE_DRIVING_FRAMEWORK_MODULES)
        self.assertEqual(missing, set())

    def test_key_algorithm_families_register_and_train_on_manifest_batch(self) -> None:
        for framework_name, fixture_root in ALGORITHM_CASES:
            with self.subTest(framework_name=framework_name):
                cfg = make_cfg(framework_name, fixture_root)
                batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
                model = build_framework(cfg)
                output = model.forward(batch)
                prediction = model.predict_action(batch)

                self.assertIn("action_loss", output)
                self.assertIsInstance(output["action_loss"], torch.Tensor)
                self.assertEqual(output["action_loss"].ndim, 0)
                self.assertTrue(torch.isfinite(output["action_loss"]))
                self.assertEqual(prediction["normalized_actions"].shape, (1, 3, 6))
                self.assertEqual(prediction["normalized_actions"].dtype, np.float32)
                self.assertTrue(model.reproduction_status)

    def test_pretraining_smoke_framework_registers_without_action_labels(self) -> None:
        cfg = make_cfg("DrivingPretrainingSmoke", "examples/nuScenes/fixtures/manifest_smoke")
        model = build_framework(cfg)
        batch = [
            {
                "action": np.zeros((1, 6), dtype=np.float32),
                "action_mask": np.array([False]),
                "world_targets": {"pretraining_task": "vqa", "question_text": "what is visible?"},
                "trainability_scope": "pretraining_only",
                "pretraining_task": "vqa",
            }
        ]

        output = model.forward(batch)
        prediction = model.predict_action(batch)

        self.assertIn("action_loss", output)
        self.assertIn("pretraining_loss", output)
        self.assertTrue(torch.isfinite(output["action_loss"]))
        self.assertEqual(prediction["normalized_actions"].shape, (1, 1, 6))

    def test_native_driving_predict_action_handles_bfloat16_weights(self) -> None:
        cfg = make_cfg("OpenDriveVLACompat", "examples/nuScenes/fixtures/manifest_smoke")
        batch = next(iter(build_dataloader(cfg, dataset_py="manifest_dataset")))
        model = build_framework(cfg).to(dtype=torch.bfloat16)

        prediction = model.predict_action(batch)

        self.assertEqual(prediction["normalized_actions"].shape, (1, 3, 6))
        self.assertEqual(prediction["normalized_actions"].dtype, np.float32)

    def test_public_algorithm_smoke_configs_exist(self) -> None:
        for framework_name, config_path in CONFIG_CASES:
            with self.subTest(framework_name=framework_name):
                text = Path(config_path).read_text(encoding="utf-8")
                self.assertIn(f"name: {framework_name}", text)
                self.assertIn("dataset_py: manifest_dataset", text)


if __name__ == "__main__":
    unittest.main()
