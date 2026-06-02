import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.run_latest_public_source_dwc_gate import (
    LATEST_PUBLIC_SOURCE_FRAMEWORKS,
    build_latest_public_source_case_plan,
    main,
    run_latest_public_source_dwc_gate,
)
from starVLA.tools.run_trainability_smoke import TrainabilitySmokeCase


class RunLatestPublicSourceDwcGateTest(unittest.TestCase):
    def test_case_plan_maps_latest_frameworks_to_real_dataset_gates(self) -> None:
        plan = build_latest_public_source_case_plan(allow_public_fixtures=True)

        self.assertEqual(
            tuple(entry["case_id"] for entry in plan),
            ("navsim_fixture", "nuscenes_fixture", "bench2drive_fixture", "nuplan_fixture", "kitti360_fixture"),
        )
        self.assertEqual(
            tuple(plan[0]["frameworks"]),
            (
                "UniWorldVLACompat",
                "OneDriveCompat",
                "AutoDriveP3Compat",
                "DynFlowDriveCompat",
                "MeanFuserCompat",
                "CoWVLACompat",
                "SimScalePlanner",
                "DVGT2Compat",
                "LightVLACompat",
            ),
        )
        self.assertEqual(
            tuple(plan[1]["frameworks"]),
            (
                "SennaCompat",
                "DrivePICompat",
                "GenieDriveCompat",
                "GenesisWorldModelCompat",
                "DGGTCompat",
                "GSDriveCompat",
                "MindDriverCompat",
                "DoScenesVLMPlanningCompat",
                "HermesV2Compat",
                "RAD2Compat",
                "DriveJEPAPlanner",
            ),
        )
        self.assertEqual(
            tuple(plan[2]["frameworks"]),
            ("SimLingoCompat", "OrionCompat", "WiseADCompat", "DeepSightCompat", "DriveMyWayCompat"),
        )
        self.assertEqual(tuple(plan[3]["frameworks"]), ("StateTransformerPlanner",))
        self.assertEqual(tuple(plan[4]["frameworks"]), ("R3DPACompat",))
        planned = tuple(framework for entry in plan for framework in entry["frameworks"])
        self.assertEqual(planned, LATEST_PUBLIC_SOURCE_FRAMEWORKS)

    def test_cli_refuses_default_public_fixtures_without_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "latest_public_source_gate.json"

            exit_code = main(["--device", "cpu", "--output", str(output_path)])

        self.assertEqual(exit_code, 2)
        self.assertFalse(output_path.exists())

    def test_cli_runs_public_fixture_smoke_when_explicitly_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "latest_public_source_gate.json"

            exit_code = main(
                [
                    "--allow-public-fixtures",
                    "--device",
                    "cpu",
                    "--output",
                    str(output_path),
                ]
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], "starvla_latest_public_source_dwc_gate_v1")
        self.assertEqual(payload["execution_scope"], "public_fixture")
        self.assertEqual(payload["required_trainability_scope"], "real_or_private_scratch")
        self.assertEqual(payload["frameworks"], list(LATEST_PUBLIC_SOURCE_FRAMEWORKS))
        self.assertEqual(payload["trainability_artifact"]["status"], "pass")
        self.assertEqual(payload["trainability_artifact"]["summary"]["framework_device_rows"], 27)

    def test_env_fallback_resolves_private_manifest_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            navsim_manifest = root / "navsim" / "manifest.jsonl"
            nuscenes_manifest = root / "nuscenes" / "manifest.jsonl"
            bench2drive_manifest = root / "bench2drive" / "manifest.jsonl"
            nuplan_manifest = root / "nuplan" / "manifest.jsonl"
            kitti360_manifest = root / "kitti360" / "manifest.jsonl"
            for manifest in (
                navsim_manifest,
                nuscenes_manifest,
                bench2drive_manifest,
                nuplan_manifest,
                kitti360_manifest,
            ):
                manifest.parent.mkdir(parents=True)
                manifest.write_text("", encoding="utf-8")

            plan = build_latest_public_source_case_plan(
                environ={
                    "STARVLA_DWC_NAVSIM_MANIFEST": str(navsim_manifest),
                    "STARVLA_DWC_NAVSIM_ROOT": str(navsim_manifest.parent),
                    "STARVLA_DWC_NUSCENES_MANIFEST": str(nuscenes_manifest),
                    "STARVLA_DWC_NUSCENES_ROOT": str(nuscenes_manifest.parent),
                    "STARVLA_DWC_BENCH2DRIVE_MANIFEST": str(bench2drive_manifest),
                    "STARVLA_DWC_BENCH2DRIVE_ROOT": str(bench2drive_manifest.parent),
                    "STARVLA_DWC_NUPLAN_MANIFEST": str(nuplan_manifest),
                    "STARVLA_DWC_NUPLAN_ROOT": str(nuplan_manifest.parent),
                    "STARVLA_DWC_KITTI360_MANIFEST": str(kitti360_manifest),
                    "STARVLA_DWC_KITTI360_ROOT": str(kitti360_manifest.parent),
                }
            )

        self.assertEqual(plan[0]["manifest_source"], "env:STARVLA_DWC_NAVSIM_MANIFEST")
        self.assertEqual(plan[1]["manifest_source"], "env:STARVLA_DWC_NUSCENES_MANIFEST")
        self.assertEqual(plan[2]["manifest_source"], "env:STARVLA_DWC_BENCH2DRIVE_MANIFEST")
        self.assertEqual(plan[3]["manifest_source"], "env:STARVLA_DWC_NUPLAN_MANIFEST")
        self.assertEqual(plan[4]["manifest_source"], "env:STARVLA_DWC_KITTI360_MANIFEST")
        self.assertEqual(plan[0]["window_root_source"], "env:STARVLA_DWC_NAVSIM_ROOT")
        self.assertEqual(plan[1]["window_root_source"], "env:STARVLA_DWC_NUSCENES_ROOT")
        self.assertEqual(plan[2]["window_root_source"], "env:STARVLA_DWC_BENCH2DRIVE_ROOT")
        self.assertEqual(plan[3]["window_root_source"], "env:STARVLA_DWC_NUPLAN_ROOT")
        self.assertEqual(plan[4]["window_root_source"], "env:STARVLA_DWC_KITTI360_ROOT")

    def test_real_scope_validation_uses_manifest_path_not_task_scope_label(self) -> None:
        case_plan = (
            {
                "case_id": "navsim_fixture",
                "dataset": "NAVSIM/OpenScene",
                "manifest_path": "/remote/workspace/starvla/navsim/manifest.jsonl",
                "manifest_source": "arg",
                "window_root": "/remote/workspace/starvla/navsim",
                "window_root_source": "arg",
                "frameworks": ["UniWorldVLACompat"],
            },
        )
        cases = (
            TrainabilitySmokeCase(
                case_id="navsim_fixture",
                dataset="NAVSIM/OpenScene",
                manifest_path="/remote/workspace/starvla/navsim/manifest.jsonl",
                window_root="/remote/workspace/starvla/navsim",
                frameworks=("UniWorldVLACompat",),
            ),
        )

        def fake_smoke(_cases, **_kwargs):
            return {
                "format": "starvla_trainability_smoke_v1",
                "status": "pass",
                "devices": ["cpu"],
                "rows": [
                    {
                        "case_id": "navsim_fixture",
                        "framework": "UniWorldVLACompat",
                        "manifest_path": "/remote/workspace/starvla/navsim/manifest.jsonl",
                        "trainability_scope": "trajectory_action",
                        "status": "pass",
                    }
                ],
                "summary": {"framework_device_rows": 1, "passed": 1, "failed": 0},
            }

        payload = run_latest_public_source_dwc_gate(
            case_plan=case_plan,
            cases=cases,
            devices=("cpu",),
            smoke_runner=fake_smoke,
        )

        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["scope_validation"]["errors"], [])


if __name__ == "__main__":
    unittest.main()
