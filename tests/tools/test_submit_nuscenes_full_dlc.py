import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.submit_nuscenes_full_dlc import build_dlc_jobs, main


class SubmitNuscenesFullDlcTest(unittest.TestCase):
    def test_builds_posix_ppu_safe_commands(self) -> None:
        jobs = build_dlc_jobs(
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            manifest_root="$STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT",
            run_root="$STARVLA_DWC_RUN_ROOT",
            suffix="test",
        )

        self.assertEqual(
            {job.framework for job in jobs},
            {"OpenDriveVLACompat", "FSDriveCompat", "ColaVLACompat"},
        )
        for job in jobs:
            with self.subTest(framework=job.framework):
                self.assertTrue(job.command.startswith("set -eu\n"))
                self.assertNotIn("pipefail", job.command)
                self.assertIn("STARVLA_PPU_REQUIRE_CUDA", job.command)
                self.assertIn("torch.cuda.is_available()", job.command)
                self.assertIn("torch.cuda.device_count()", job.command)
                self.assertIn("starVLA.tools.validate_manifest", job.command)
                self.assertLess(
                    job.command.index("starVLA.tools.validate_manifest"),
                    job.command.index("accelerate launch"),
                )
                self.assertIn("--num_processes \"${STARVLA_DLC_NUM_PROCESSES:-16}\"", job.command)
                self.assertIn("--datasets.vla_data.manifest_path", job.command)
                self.assertIn("--trainer.max_train_steps=50000", job.command)
                self.assertNotIn(" datasets.vla_data.manifest_path=", job.command)
                self.assertIn("starVLA.eval.nuscenes_planning_eval", job.command)
                self.assertIn("nuscenes_val_planning_metrics.json", job.command)
                self.assertNotIn("/remote/workspace", job.command)

    def test_argv_uses_worker_resources_without_prepaid_worker_spec(self) -> None:
        job = build_dlc_jobs(
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            manifest_root="$STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT",
            run_root="$STARVLA_DWC_RUN_ROOT",
            suffix="test",
        )[0]

        argv = job.argv("/path/to/dlc")

        self.assertIn("--worker_gpu", argv)
        self.assertIn("16", argv)
        self.assertIn("--worker_cpu", argv)
        self.assertIn("176", argv)
        self.assertIn("--priority", argv)
        self.assertEqual(argv[argv.index("--priority") + 1], "9")
        self.assertIn("--oversold_type", argv)
        self.assertEqual(argv[argv.index("--oversold_type") + 1], "ForbiddenQuotaOverSold")
        self.assertIn("--aimaster_args", argv)
        self.assertIn("--enable-job-hang-detection=True", argv[argv.index("--aimaster_args") + 1])
        self.assertIn("--data_source_uris", argv)
        self.assertNotIn("--worker_spec", argv)
        self.assertNotIn("--master_spec", argv)

    def test_cli_dry_run_writes_json_without_submitting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "jobs.json"

            exit_code = main(
                [
                    "--dry-run",
                    "--output-json",
                    str(output_path),
                    "--workspace-id",
                    "workspace-test",
                    "--resource-id",
                    "resource-test",
                    "--image",
                    "registry.example/starvla:ppu",
                    "--data-source-uri",
                    "bmcpfs://example/",
                    "--code-root",
                    "$STARVLA_DWC_CODE_ROOT",
                    "--manifest-root",
                    "$STARVLA_DWC_NUSCENES_FULL_MANIFEST_ROOT",
                    "--run-root",
                    "$STARVLA_DWC_RUN_ROOT",
                    "--suffix",
                    "test",
                ]
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], "starvla_nuscenes_full_dlc_submission_v1")
        self.assertTrue(payload["dry_run"])
        self.assertEqual(len(payload["jobs"]), 3)
        self.assertEqual(payload["jobs"][0]["status"], "dry_run")
        self.assertEqual(payload["jobs"][0]["priority"], 9)
        self.assertEqual(payload["jobs"][0]["oversold_type"], "ForbiddenQuotaOverSold")


if __name__ == "__main__":
    unittest.main()
