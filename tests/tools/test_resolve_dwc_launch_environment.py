import json
import tempfile
import unittest
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN
from starVLA.tools.resolve_dwc_launch_environment import (
    FORMAT_VERSION,
    build_dwc_launch_environment,
    main,
    render_shell_exports,
)


class ResolveDwcLaunchEnvironmentTest(unittest.TestCase):
    def test_resolver_exports_ready_real_manifest_envs_and_blocks_missing_p2_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability = root / "trainability.json"
            readiness = root / "readiness.json"
            audit = root / "dwc_audit.json"
            trainability.write_text(json.dumps(_trainability_payload()), encoding="utf-8")
            readiness.write_text(json.dumps(_readiness_payload()), encoding="utf-8")
            audit.write_text(json.dumps(_dwc_audit_payload()), encoding="utf-8")

            payload = build_dwc_launch_environment(
                trainability_artifacts=(trainability,),
                readiness_artifact=readiness,
                dwc_audit_artifact=audit,
                output_root="/tmp/starvla",
                device="cpu",
            )

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["summary"]["datasets"], 8)
        self.assertEqual(payload["summary"]["ready_algorithm_rows"], len(REPRODUCTION_PLAN) - 1)
        self.assertEqual(payload["summary"]["env_ready_datasets"], 6)
        self.assertEqual(payload["summary"]["blocked_datasets"], 2)
        self.assertEqual(payload["summary"]["env_exports"], 18)
        self.assertEqual(payload["env_exports"]["STARVLA_DWC_NAVSIM_MANIFEST"], "/mnt/dwc/navsim/manifest.jsonl")
        self.assertEqual(payload["env_exports"]["STARVLA_DWC_NAVSIM_ROOT"], "/mnt/dwc/navsim")
        self.assertEqual(payload["env_exports"]["STARVLA_DWC_NAVSIM_WINDOW_ROOT"], "/mnt/dwc/navsim")
        self.assertEqual(payload["env_exports"]["STARVLA_DWC_PANDASET_ROOT"], "/mnt/dwc/pandaset")
        self.assertEqual(payload["env_exports"]["STARVLA_DWC_PANDASET_WINDOW_ROOT"], "/mnt/dwc/pandaset")
        self.assertNotIn("STARVLA_DWC_ARGOVERSE2_MANIFEST", payload["env_exports"])
        self.assertNotIn("STARVLA_DWC_ARGOVERSE2_ROOT", payload["env_exports"])
        self.assertNotIn("STARVLA_DWC_KITTI360_MANIFEST", payload["env_exports"])

        rows = {row["dataset"]: row for row in payload["dataset_rows"]}
        self.assertEqual(rows["NAVSIM/OpenScene"]["launch_status"], "ready")
        self.assertEqual(rows["nuPlan"]["launch_status"], "ready")
        self.assertEqual(rows["PandaSet"]["launch_status"], "base_ready")
        self.assertEqual(rows["Argoverse 2"]["launch_status"], "blocked_missing_trainability")
        self.assertIn("standard_root_missing", rows["Argoverse 2"]["blockers"])
        self.assertIn("dwc_candidate_non_standard:kitti360", rows["KITTI-360"]["blockers"])
        self.assertIn("run_trainability_smoke", payload["commands"]["dataset_trainability"][0])
        self.assertIn("audit_dwc_sota_readiness", payload["commands"]["horizontal_readiness"])

    def test_shell_render_contains_exports_commands_and_blockers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability = Path(tmp_dir) / "trainability.json"
            readiness = Path(tmp_dir) / "readiness.json"
            audit = Path(tmp_dir) / "dwc_audit.json"
            trainability.write_text(json.dumps(_trainability_payload()), encoding="utf-8")
            readiness.write_text(json.dumps(_readiness_payload()), encoding="utf-8")
            audit.write_text(json.dumps(_dwc_audit_payload()), encoding="utf-8")

            payload = build_dwc_launch_environment(
                trainability_artifacts=(trainability,),
                readiness_artifact=readiness,
                dwc_audit_artifact=audit,
                output_root="/tmp/starvla",
                device="cpu",
            )
            shell = render_shell_exports(payload)

        self.assertIn("export STARVLA_DWC_NAVSIM_MANIFEST=\"/mnt/dwc/navsim/manifest.jsonl\"", shell)
        self.assertIn("export STARVLA_DWC_NAVSIM_ROOT=\"/mnt/dwc/navsim\"", shell)
        self.assertIn("export STARVLA_DWC_NAVSIM_WINDOW_ROOT=\"/mnt/dwc/navsim\"", shell)
        self.assertIn("KMP_DUPLICATE_LIB_OK=TRUE python3 -m starVLA.tools.run_trainability_smoke", shell)
        self.assertIn("# Argoverse 2:", shell)
        self.assertIn("dwc_audit_missing_dataset:argoverse2", shell)
        self.assertNotIn("export STARVLA_DWC_ARGOVERSE2_MANIFEST", shell)

    def test_public_fixture_scope_can_resolve_public_rows_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            trainability = Path(tmp_dir) / "trainability.json"
            trainability.write_text(
                json.dumps(
                    {
                        "rows": [
                            _row(
                                "NAVSIM/OpenScene",
                                "DrivingPDMPlanner",
                                "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
                                "examples/NAVSIM/fixtures/manifest_smoke",
                            )
                        ]
                    }
                ),
                encoding="utf-8",
            )

            payload = build_dwc_launch_environment(
                trainability_artifacts=(trainability,),
                required_scope="public_fixture",
            )

        navsim = next(row for row in payload["dataset_rows"] if row["dataset"] == "NAVSIM/OpenScene")
        self.assertEqual(navsim["launch_status"], "blocked_partial")
        self.assertEqual(
            payload["env_exports"]["STARVLA_DWC_NAVSIM_MANIFEST"],
            "examples/NAVSIM/fixtures/manifest_smoke/manifest.jsonl",
        )
        self.assertEqual(
            payload["env_exports"]["STARVLA_DWC_NAVSIM_ROOT"],
            "examples/NAVSIM/fixtures/manifest_smoke",
        )

    def test_cli_writes_json_and_shell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trainability = root / "trainability.json"
            output_json = root / "launch_env.json"
            output_sh = root / "launch_env.sh"
            trainability.write_text(json.dumps(_trainability_payload()), encoding="utf-8")

            exit_code = main(
                [
                    "--trainability-artifact",
                    str(trainability),
                    "--output-json",
                    str(output_json),
                    "--output-sh",
                    str(output_sh),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            shell = output_sh.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertIn("STARVLA_DWC_NAVSIM_ROOT", shell)
        self.assertIn("STARVLA_DWC_NAVSIM_MANIFEST", shell)


def _trainability_payload() -> dict[str, object]:
    rows = []
    dataset_roots = {
        "NAVSIM/OpenScene": "/mnt/dwc/navsim",
        "nuScenes mini": "/mnt/dwc/nuscenes",
        "Waymo E2E/WOD-E2E": "/mnt/dwc/waymo",
        "Bench2Drive": "/mnt/dwc/bench2drive",
        "nuPlan": "/mnt/dwc/nuplan",
        "KITTI-360": "/mnt/dwc/kitti360",
        "PandaSet": "/mnt/dwc/pandaset",
    }
    for entry in REPRODUCTION_PLAN:
        if entry.dataset == "KITTI-360":
            continue
        rows.append(
            _row(
                entry.dataset,
                entry.framework_name,
                f"{dataset_roots[entry.dataset]}/manifest.jsonl",
                dataset_roots[entry.dataset],
            )
        )
    rows.extend(
        (
            _row("nuPlan", "DrivingTrajectorySmoke", "/mnt/dwc/nuplan/manifest.jsonl", "/mnt/dwc/nuplan"),
            _row("nuPlan", "DriveWorldVLACompat", "/mnt/dwc/nuplan/manifest.jsonl", "/mnt/dwc/nuplan"),
            _row("PandaSet", "DrivingTrajectorySmoke", "/mnt/dwc/pandaset/manifest.jsonl", "/mnt/dwc/pandaset"),
            _row("PandaSet", "DriveWorldVLACompat", "/mnt/dwc/pandaset/manifest.jsonl", "/mnt/dwc/pandaset"),
        )
    )
    return {"format": "starvla_trainability_smoke_v1", "status": "pass", "rows": rows}


def _row(dataset: str, framework: str, manifest_path: str, window_root: str) -> dict[str, object]:
    return {
        "dataset": dataset,
        "framework": framework,
        "device": "cuda",
        "finite": True,
        "backward_ok": True,
        "parameter_delta": 1e-4,
        "status": "pass",
        "manifest_path": manifest_path,
        "window_root": window_root,
    }


def _readiness_payload() -> dict[str, object]:
    return {
        "dataset_rows": [
            {
                "dataset": "Argoverse 2",
                "blockers": ["standard_root_missing", "official_blocker_status:av2_standard_sensor_root:data_blocked"],
            },
            {
                "dataset": "KITTI-360",
                "blockers": ["standard_raw_root_unconfirmed"],
            },
        ]
    }


def _dwc_audit_payload() -> dict[str, object]:
    return {
        "gates": {
            "p2_py123d": {
                "missing_datasets": ["argoverse2", "kitti360"],
                "candidate_roots": {
                    "argoverse2": [
                        {
                            "path": "/mnt/public/av2_vqa",
                            "status": "candidate_non_standard",
                            "issues": ["missing_av2_standard_sensor_split"],
                        }
                    ],
                    "kitti360": [
                        {
                            "path": "/mnt/public/kitti360/data",
                            "status": "candidate_non_standard",
                            "issues": ["non_standard_kitti360_fallback_data_dir"],
                        }
                    ],
                },
            }
        }
    }


if __name__ == "__main__":
    unittest.main()
