import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from starVLA.tools.submit_colavla_checkpoint_evals import (
    DEFAULT_COLAVLA_EVAL_AIMASTER_ARGS,
    PathRewrite,
    build_checkpoint_candidates,
    build_eval_jobs,
    build_parser,
    default_suffix_prefix,
    discover_remote_checkpoints,
    parse_path_rewrite,
    render_payload,
    rewrite_path,
    sync_command_scripts,
)


class SubmitColaVLACheckpointEvalsTest(unittest.TestCase):
    def test_discovers_missing_checkpoint_evals_and_skips_existing_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_root = root / "train"
            output_root = root / "outputs"
            checkpoint_root.mkdir()
            output_root.mkdir()
            (checkpoint_root / "iter_500.pth").write_bytes(b"ckpt500")
            (checkpoint_root / "iter_1000.pth").write_bytes(b"ckpt1000")
            existing_metric = (
                output_root
                / "colavla_nuscenes_eval_upstream_r30_gate_iter500"
                / "colavla_metric_summary.json"
            )
            existing_metric.parent.mkdir(parents=True)
            existing_metric.write_text(json.dumps({"l2_3s": 1.0}) + "\n", encoding="utf-8")

            candidates = build_checkpoint_candidates(
                checkpoint_root=checkpoint_root,
                output_root=output_root,
                train_run_id="colavla_nuscenes_upstream_r30_gate",
                path_rewrites=[PathRewrite(str(root), "/remote/data/workdir")],
            )

            self.assertEqual([candidate.iteration for candidate in candidates], [1000])
            self.assertEqual(candidates[0].suffix, "r30_gate_iter1000")
            self.assertEqual(candidates[0].eval_run_id, "colavla_nuscenes_eval_upstream_r30_gate_iter1000")
            self.assertTrue(candidates[0].checkpoint_path.endswith("/train/iter_1000.pth"))
            self.assertTrue(candidates[0].checkpoint_path.startswith("/remote/data/workdir/"))

    def test_builds_standard_colavla_eval_job_for_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = Path(tmp) / "train"
            output_root = Path(tmp) / "outputs"
            checkpoint_root.mkdir()
            output_root.mkdir()
            (checkpoint_root / "iter_500.pth").write_bytes(b"ckpt")
            candidates = build_checkpoint_candidates(
                checkpoint_root=checkpoint_root,
                output_root=output_root,
                train_run_id="colavla_nuscenes_upstream_r30_gate",
            )

            jobs = build_eval_jobs(
                candidates=candidates,
                workspace_id="workspace-test",
                resource_id="resource-test",
                image="registry.example/starvla:ppu",
                data_source_uri="bmcpfs://example/",
                data_mount="/remote/data/",
                code_root="$STARVLA_DWC_CODE_ROOT",
                env_path="$STARVLA_DWC_COLAVLA_ENV",
                mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
                nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
                artifact_root="$STARVLA_DWC_COLAVLA_ARTIFACT_ROOT",
                output_root="$STARVLA_DWC_OUTPUT_ROOT",
                train_run_id="colavla_nuscenes_upstream_r30_gate",
                worker_count="1",
                worker_cpu="44",
                worker_gpu="4",
                worker_memory="425Gi",
                worker_shared_memory="400Gi",
                priority=1,
                oversold_type="ForbiddenQuotaOverSold",
                aimaster_args="",
                remote_command_script_dir="/remote/data/workdir/scripts",
                local_command_script_dir=str(Path(tmp) / "scripts"),
            )

            self.assertEqual(len(jobs), 1)
            candidate, job = jobs[0]
            self.assertEqual(candidate.iteration, 500)
            self.assertEqual(job.algorithm, "colavla_eval")
            self.assertIn("starvla-upstream-colavla-eval-nusc-r30_gate_iter500", job.display_name)
            self.assertEqual(job.command, "bash /remote/data/workdir/scripts/colavla_eval_r30_gate_iter500.sh")
            script_text = (Path(tmp) / "scripts" / "colavla_eval_r30_gate_iter500.sh").read_text()
            self.assertIn("iter_500.pth", script_text)
            self.assertIn("STARVLA_DISABLE_MMCV_OPTIONAL_EXTS", script_text)
            self.assertIn("patched mmcv optional ops guard", script_text)
            self.assertLess(
                script_text.index("patched mmcv optional ops guard"),
                script_text.index("from mmdet.datasets import build_dataset"),
            )

    def test_accepts_explicit_remote_checkpoint_path_without_local_scan(self) -> None:
        candidates = build_checkpoint_candidates(
            checkpoint_paths=[
                "/remote/data/workdir/outputs/starvla_drive/upstream_colavla/train/iter_500.pth"
            ],
            output_root="/not/mounted/outputs",
            train_run_id="colavla_nuscenes_upstream_r30_gate",
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].iteration, 500)
        self.assertEqual(
            candidates[0].checkpoint_path,
            "/remote/data/workdir/outputs/starvla_drive/upstream_colavla/train/iter_500.pth",
        )

    def test_discovers_remote_checkpoints_over_ssh_sorted_by_iteration(self) -> None:
        stdout = "\n".join(
            [
                "/remote/workspace/run/iter_5000.pth",
                "/remote/workspace/run/iter_4000.pth",
                "",
            ]
        )
        with patch("starVLA.tools.submit_colavla_checkpoint_evals.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess(
                args=["ssh"],
                returncode=0,
                stdout=stdout,
                stderr="",
            )

            paths = discover_remote_checkpoints("internal-dsw", "/remote/workspace/run")

        self.assertEqual(
            paths,
            [
                "/remote/workspace/run/iter_4000.pth",
                "/remote/workspace/run/iter_5000.pth",
            ],
        )
        run.assert_called_once_with(
            [
                "ssh",
                "internal-dsw",
                "find",
                "/remote/workspace/run",
                "-maxdepth",
                "1",
                "-type",
                "f",
                "-name",
                "iter_*.pth",
                "-print",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_parse_and_apply_path_rewrite(self) -> None:
        rewrite = parse_path_rewrite("/remote/workspace=/remote/data")

        self.assertEqual(rewrite_path("/remote/workspace/a/b", [rewrite]), "/remote/data/a/b")
        self.assertEqual(rewrite_path("/other/a/b", [rewrite]), "/other/a/b")

    def test_default_suffix_prefix_removes_train_run_prefix(self) -> None:
        self.assertEqual(
            default_suffix_prefix("colavla_nuscenes_upstream_r30_full"),
            "r30_full",
        )

    def test_parser_defaults_disable_metric_gate_restart(self) -> None:
        args = build_parser().parse_args(
            [
                "--checkpoint-path",
                "/remote/data/run/iter_500.pth",
                "--train-run-id",
                "colavla_nuscenes_upstream_r30_gate",
                "--code-root",
                "/code",
                "--env-path",
                "/env",
                "--mmlab-root",
                "/mmlab",
                "--nuscenes-root",
                "/nusc",
                "--artifact-root",
                "/artifacts",
                "--output-root",
                "/outputs",
                "--data-source-uri",
                "bmcpfs://example/",
            ]
        )

        self.assertEqual(args.aimaster_args, DEFAULT_COLAVLA_EVAL_AIMASTER_ARGS)
        self.assertIn("--max-num-of-job-restart=0", args.aimaster_args)

    def test_render_payload_includes_checkpoint_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = Path(tmp) / "train"
            output_root = Path(tmp) / "outputs"
            checkpoint_root.mkdir()
            output_root.mkdir()
            (checkpoint_root / "iter_500.pth").write_bytes(b"ckpt")
            candidates = build_checkpoint_candidates(
                checkpoint_root=checkpoint_root,
                output_root=output_root,
                train_run_id="colavla_nuscenes_upstream_r30_gate",
            )
            jobs = build_eval_jobs(
                candidates=candidates,
                workspace_id="workspace-test",
                resource_id="resource-test",
                image="registry.example/starvla:ppu",
                data_source_uri="bmcpfs://example/",
                data_mount="/remote/data/",
                code_root="$STARVLA_DWC_CODE_ROOT",
                env_path="$STARVLA_DWC_COLAVLA_ENV",
                mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
                nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
                artifact_root="$STARVLA_DWC_COLAVLA_ARTIFACT_ROOT",
                output_root="$STARVLA_DWC_OUTPUT_ROOT",
                train_run_id="colavla_nuscenes_upstream_r30_gate",
                worker_count="1",
                worker_cpu="44",
                worker_gpu="4",
                worker_memory="425Gi",
                worker_shared_memory="400Gi",
                priority=1,
                oversold_type="ForbiddenQuotaOverSold",
                aimaster_args="",
            )

            payload = render_payload(candidates=candidates, jobs=jobs, dlc_bin="/bin/dlc")

            self.assertEqual(payload["format"], "starvla_colavla_checkpoint_eval_submission_v1")
            self.assertEqual(payload["job_count"], 1)
            self.assertEqual(payload["jobs"][0]["checkpoint_iteration"], 500)
            self.assertIn("colavla_metric_summary", payload["claim_boundary"])

    def test_sync_command_scripts_copies_only_requested_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp)
            (local_dir / "wanted.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (local_dir / "stale.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with patch("starVLA.tools.submit_colavla_checkpoint_evals.subprocess.run") as run:
                copied = sync_command_scripts(
                    local_command_script_dir=local_dir,
                    host="internal-dsw",
                    destination_dir="/remote/workspace/scripts",
                    script_names=["wanted.sh"],
                )

            self.assertEqual(copied, ["internal-dsw:/remote/workspace/scripts/wanted.sh"])
            run.assert_has_calls(
                [
                    call(["ssh", "internal-dsw", "mkdir", "-p", "/remote/workspace/scripts"], check=True),
                    call(
                        [
                            "scp",
                            str(local_dir / "wanted.sh"),
                            "internal-dsw:/remote/workspace/scripts/wanted.sh",
                        ],
                        check=True,
                    ),
                ]
            )
            self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
