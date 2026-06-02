import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.audit_unidrivevla_example import (
    FORMAT_VERSION,
    _nuscenes_released_metric_artifact_gate,
    build_unidrivevla_example_audit,
    main,
    render_markdown,
)


class AuditUniDriveVLAExampleTest(unittest.TestCase):
    def test_audit_reports_local_smoke_and_official_blockers(self) -> None:
        payload = build_unidrivevla_example_audit(check_hf=False, env={})
        gates = {gate["gate_id"]: gate for gate in payload["gates"]}

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["status"], "blocked")
        self.assertEqual(gates["upstream_source"]["status"], "pass")
        self.assertEqual(gates["starvla_compatibility_assets"]["status"], "pass")
        self.assertEqual(gates["released_hf_checkpoint_metadata"]["status"], "not_checked")
        self.assertEqual(gates["bench2drive_released_checkpoint_official_metric"]["status"], "blocked")
        self.assertIn(
            "STARVLA_UNIDRIVEVLA_B2D_STAGE3 or CHECKPOINT",
            gates["bench2drive_released_checkpoint_official_metric"]["missing"],
        )
        self.assertIn(
            "NUSCENES_ROOT",
            gates["nuscenes_released_checkpoint_official_metric"]["missing"],
        )
        self.assertIn("upstream_bench2drive_stage3_eval", payload["commands"])

    def test_env_paths_can_satisfy_heavy_artifact_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            b2d_ckpt = root / "b2d.pt"
            nusc_ckpt = root / "nusc.pt"
            carla = root / "carla"
            nusc = root / "nuscenes"
            infos = root / "infos"
            occ = root / "occvae_latest.pth"
            bench_data = root / "bench2drive_data"
            qwen = root / "qwen"
            for path in (b2d_ckpt, nusc_ckpt, occ):
                path.write_text("placeholder", encoding="utf-8")
            for path in (carla, nusc, infos, bench_data, qwen):
                path.mkdir()

            payload = build_unidrivevla_example_audit(
                check_hf=False,
                env={
                    "STARVLA_UNIDRIVEVLA_B2D_STAGE3": str(b2d_ckpt),
                    "CARLA_ROOT": str(carla),
                    "STARVLA_UNIDRIVEVLA_NUSC_BASE_STAGE3": str(nusc_ckpt),
                    "NUSCENES_ROOT": str(nusc),
                    "DATA_INFOS_ROOT": str(infos),
                    "OCCWORLD_VAE_PATH": str(occ),
                    "STARVLA_BENCH2DRIVE_DATA_ROOT": str(bench_data),
                    "VLM_PRETRAINED_PATH": str(qwen),
                },
            )
            gates = {gate["gate_id"]: gate for gate in payload["gates"]}

        self.assertEqual(gates["bench2drive_released_checkpoint_official_metric"]["status"], "pass")
        self.assertEqual(gates["nuscenes_released_checkpoint_official_metric"]["status"], "pass")
        self.assertEqual(gates["zero_to_one_training_recipe_inputs"]["status"], "pass")

    def test_nuscenes_metric_gate_requires_partial_boundary_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact = Path(tmp_dir) / "unidrivevlacompat.json"
            artifact.write_text(
                json.dumps(
                    {
                        "format": "starvla_unidrivevla_nuscenes_metric_v1",
                        "claim_level": "official_metric_comparable_partial",
                        "faithful_reproduction_ready": False,
                        "fidelity_audit": {
                            "claim_level": "official_metric_comparable_partial",
                            "faithful_reproduction_ready": False,
                        },
                        "official_metric_comparable_surfaces": ["detection", "map"],
                        "not_paper_comparable_surfaces": ["tracking", "planning"],
                        "metrics": {
                            "tracking": {
                                "claim": "tracking_motfix_nonzero_not_paper_comparable",
                                "metric_nonzero_after_motfix": True,
                                "paper_comparable": False,
                            },
                            "planning": {
                                "claim": "strict_planning_artifact_exists_bev_parity_missing",
                                "strict_planning_artifact_exists": True,
                                "bev_planning_parity_ready": False,
                                "paper_comparable": False,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            gate = _nuscenes_released_metric_artifact_gate(artifact)

        self.assertEqual(gate["status"], "pass")
        self.assertEqual(gate["missing"], [])
        self.assertIn("claim_level:official_metric_comparable_partial", gate["evidence"])
        self.assertIn("tracking:motfix_nonzero_not_paper_comparable", gate["evidence"])
        self.assertIn("planning:strict_artifact_exists_bev_parity_missing", gate["evidence"])
        self.assertIn("faithful_reproduction_ready:false", gate["evidence"])

    def test_markdown_and_cli_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "unidrive_audit.json"
            output_md = root / "unidrive_audit.md"

            exit_code = main(["--output-json", str(output_json), "--output-md", str(output_md)])
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertIn("bench2drive_released_checkpoint_official_metric", markdown)
        self.assertEqual(render_markdown(payload), markdown)


if __name__ == "__main__":
    unittest.main()
