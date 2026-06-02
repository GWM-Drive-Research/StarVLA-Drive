import unittest

from starVLA.tools.submit_onevl_dlc import _extract_job_id, build_onevl_dlc_job


class SubmitOneVLDlcTest(unittest.TestCase):
    def test_builds_asset_download_job(self) -> None:
        job = build_onevl_dlc_job(
            phase="assets",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="assets",
            worker_gpu="0",
        )

        self.assertEqual(job.phase, "assets")
        self.assertIn("resolve_onevl_assets", job.command)
        self.assertIn("--download", job.command)
        self.assertIn("--check-remote", job.command)
        self.assertIn("HF_ENDPOINT", job.command)
        self.assertIn("onevl_public_assets.env", job.command)
        self.assertNotIn("infer_onevl.py", job.command)
        self.assertIn("--worker_gpu", job.argv("dlc"))
        self.assertIn("0", job.argv("dlc"))

    def test_builds_released_checkpoint_infer_job_with_metric_bridge(self) -> None:
        job = build_onevl_dlc_job(
            phase="infer",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
            model_path="$STARVLA_ONEVL_MODEL_PATH",
            manifest_path="$STARVLA_DWC_NAVSIM_MANIFEST",
            image_base_path="$STARVLA_ONEVL_IMAGE_BASE_PATH",
            navsim_ref_json="$STARVLA_ONEVL_NAVSIM_REF_JSON",
        )

        self.assertEqual(job.phase, "infer")
        self.assertIn("starvla-onevl-infer-r1", job.display_name)
        self.assertIn("third_party/onevl/infer_onevl.py", job.command)
        self.assertIn("patch_onevl_upstream", job.command)
        self.assertIn("onevl_upstream_inference export-set", job.command)
        self.assertIn("onevl_upstream_inference convert-predictions", job.command)
        self.assertIn("onevl_upstream_inference convert-navsim-eval", job.command)
        self.assertIn("$STARVLA_ONEVL_NAVSIM_REF_JSON", job.command)
        self.assertIn("--prefix_k 0", job.command)
        self.assertIn("--float_head_type mlp", job.command)
        self.assertIn("--float_head_only", job.command)
        self.assertNotIn("--visual_decoder_explain", job.command)
        self.assertNotIn("train_starvla.py", job.command)

    def test_infer_job_can_use_upstream_test_set_directly(self) -> None:
        job = build_onevl_dlc_job(
            phase="infer",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="full-test",
            model_path="$STARVLA_ONEVL_MODEL_PATH",
            test_set_path="$STARVLA_ONEVL_TEST_SET_PATH",
            image_base_path="$STARVLA_ONEVL_IMAGE_BASE_PATH",
            navsim_ref_json="$STARVLA_ONEVL_NAVSIM_REF_JSON",
        )

        self.assertIn('TEST_SET_PATH="$STARVLA_ONEVL_TEST_SET_PATH"', job.command)
        self.assertIn('test -f "${TEST_SET_PATH}"', job.command)
        self.assertIn('--test_set_path "${TEST_SET_PATH}"', job.command)
        self.assertNotIn("onevl_upstream_inference export-set", job.command)
        self.assertNotIn("--manifest", job.command)

    def test_infer_job_uses_upstream_multigpu_launcher_when_requested(self) -> None:
        job = build_onevl_dlc_job(
            phase="infer",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="full-test-mg4",
            model_path="$STARVLA_ONEVL_MODEL_PATH",
            test_set_path="$STARVLA_ONEVL_TEST_SET_PATH",
            image_base_path="$STARVLA_ONEVL_IMAGE_BASE_PATH",
            navsim_ref_json="$STARVLA_ONEVL_NAVSIM_REF_JSON",
            inference_use_run_infer=True,
            worker_gpu="4",
        )

        self.assertIn('bash "${ONEVL_ROOT}/run_infer.sh"', job.command)
        self.assertIn('MODEL_PATH="$STARVLA_ONEVL_MODEL_PATH"', job.command)
        self.assertIn('TEST_SET_PATH="${TEST_SET_PATH}"', job.command)
        self.assertIn('FLOAT_HEAD_ONLY="true"', job.command)
        self.assertIn('OUTPUT_PATH="${WORK_DIR}/onevl_navsim_predictions.json"', job.command)
        self.assertNotIn('python3 "${ONEVL_ROOT}/infer_onevl.py"', job.command)

    def test_builds_exact_navsim_metric_replay_job(self) -> None:
        job = build_onevl_dlc_job(
            phase="metric_exact",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="metric",
            navsim_submission_pkl="$STARVLA_ONEVL_NAVSIM_SUBMISSION_PKL",
            navsim_score_csv="$STARVLA_ONEVL_NAVSIM_EXACT_SCORE_CSV",
            navsim_predictions_json="$STARVLA_ONEVL_NAVSIM_PREDICTIONS_JSON",
            navsim_eval_json="$STARVLA_ONEVL_NAVSIM_EVAL_JSON",
            navsim_devkit_root="$NAVSIM_DEVKIT_ROOT",
            navsim_metric_cache="$NAVSIM_METRIC_CACHE",
            navsim_eval_python="$NAVSIM_EVAL_PYTHON",
            worker_gpu="0",
        )

        self.assertEqual(job.phase, "metric_exact")
        self.assertIn("run_pdm_score_from_submission.py", job.command)
        self.assertIn("submission_file_path=\"${SUBMISSION_FILE}\"", job.command)
        self.assertIn("metric_cache_path=\"${METRIC_CACHE}\"", job.command)
        self.assertIn("output_dir=\"${SCORE_DIR}\"", job.command)
        self.assertIn("run_pdm_score_from_submission.log", job.command)
        self.assertIn("LATEST_CSV", job.command)
        self.assertIn("onevl_navsim_exact.json", job.command)
        self.assertIn("--artifact-origin starvla_official_run", job.command)
        self.assertIn("--predictions-json \"$STARVLA_ONEVL_NAVSIM_PREDICTIONS_JSON\"", job.command)
        self.assertIn("--eval-json \"$STARVLA_ONEVL_NAVSIM_EVAL_JSON\"", job.command)
        self.assertIn("onevl_navsim_exact_manifest.json", job.command)
        self.assertNotIn("infer_onevl.py", job.command)

    def test_builds_stage2_training_job_from_upstream_training_recipe(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_stage2",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="stage2",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            visual_aux_model_path="$STARVLA_ONEVL_VISUAL_AUX_DECODER",
            train_jsonl="$STARVLA_ONEVL_TRAIN_JSONL",
            training_max_steps=1,
            training_save_steps=1,
            training_image_root="$STARVLA_ONEVL_TRAIN_IMAGE_ROOT",
            training_batch_size=1,
            training_deepspeed="zero2_offload",
            training_cuda_alloc_conf="expandable_segments:True",
            training_stage0_model_path="$STARVLA_ONEVL_STAGE0_CKPT",
            training_stage1_model_path="$STARVLA_ONEVL_STAGE1_CKPT",
            oversold_type="AcceptQuotaOverSold",
        )

        self.assertEqual(job.phase, "train_stage2")
        self.assertIn("AcceptQuotaOverSold", job.argv("dlc"))
        self.assertIn("onevl_training_recipe", job.command)
        self.assertIn("stage2_e2e.sh", job.command)
        self.assertIn("swift.cli.main", job.command)
        self.assertIn("--swift-bin", job.command)
        self.assertIn("--max-steps \"1\"", job.command)
        self.assertIn("--save-steps \"1\"", job.command)
        self.assertIn("--image-root \"$STARVLA_ONEVL_TRAIN_IMAGE_ROOT\"", job.command)
        self.assertIn("--per-device-train-batch-size \"1\"", job.command)
        self.assertIn("--deepspeed \"zero2_offload\"", job.command)
        self.assertIn("export PYTORCH_CUDA_ALLOC_CONF=\"expandable_segments:True\"", job.command)
        self.assertIn("--stage0-model-path \"$STARVLA_ONEVL_STAGE0_CKPT\"", job.command)
        self.assertIn("--stage1-model-path \"$STARVLA_ONEVL_STAGE1_CKPT\"", job.command)
        self.assertIn("latest_checkpoint()", job.command)
        self.assertIn("onevl_train_stage_manifest.json", job.command)
        self.assertIn("\"stage_name\": stage_name", job.command)
        self.assertIn("patch_onevl_upstream", job.command)
        self.assertIn("BITSANDBYTES_NOWELCOME", job.command)
        self.assertIn("STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT", job.command)
        self.assertIn("sitecustomize.py", job.command)
        self.assertIn("_is_bitsandbytes", job.command)
        self.assertIn("_util.find_spec = _find_spec", job.command)
        self.assertIn("keep_torch_compile", job.command)
        self.assertIn("_Accelerator.unwrap_model = _unwrap_model", job.command)
        self.assertIn("$STARVLA_ONEVL_VISUAL_AUX_DECODER", job.command)
        self.assertIn("third_party/onevl_training", job.command)
        self.assertNotIn("OneVLCompat", job.command)

    def test_builds_stage2_training_resume_job_from_upstream_checkpoint(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_stage2",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/workspace",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="stage2-resume",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            visual_aux_model_path="$STARVLA_ONEVL_VISUAL_AUX_DECODER",
            train_jsonl="$STARVLA_ONEVL_TRAIN_JSONL",
            swift_bin="$STARVLA_ONEVL_TRAINING_PYTHON",
            training_stage0_model_path="$STARVLA_ONEVL_STAGE0_CKPT",
            training_stage1_model_path="$STARVLA_ONEVL_STAGE1_CKPT",
            training_stage2_resume_from_checkpoint="$STARVLA_ONEVL_STAGE2_RESUME_CKPT",
            training_launch_mode="direct_sft",
        )

        self.assertEqual(job.phase, "train_stage2")
        self.assertIn("--stage0-model-path \"$STARVLA_ONEVL_STAGE0_CKPT\"", job.command)
        self.assertIn("--stage1-model-path \"$STARVLA_ONEVL_STAGE1_CKPT\"", job.command)
        self.assertIn("--stage2-resume-from-checkpoint \"$STARVLA_ONEVL_STAGE2_RESUME_CKPT\"", job.command)
        self.assertIn("stage2_e2e.sh", job.command)
        self.assertIn("swift_direct_sft", job.command)

    def test_builds_direct_sft_training_job_for_traceable_smokes(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_stage0",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/workspace",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="stage0-direct",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            visual_aux_model_path="$STARVLA_ONEVL_VISUAL_AUX_DECODER",
            train_jsonl="$STARVLA_ONEVL_TRAIN_JSONL",
            swift_bin="$STARVLA_ONEVL_TRAINING_PYTHON",
            training_max_steps=1,
            training_launch_mode="direct_sft",
        )

        self.assertIn("TRAINING_LAUNCH_MODE=\"direct_sft\"", job.command)
        self.assertIn("swift_direct_sft", job.command)
        self.assertIn("swift/cli/sft.py", job.command)
        self.assertIn("unset NPROC_PER_NODE NNODES NODE_RANK", job.command)
        self.assertIn("export RANK=\"${RANK:-0}\"", job.command)
        self.assertIn("export WORLD_SIZE=\"${WORLD_SIZE:-1}\"", job.command)
        self.assertIn("export LOCAL_RANK=\"${LOCAL_RANK:-0}\"", job.command)
        self.assertIn("--max-steps \"1\"", job.command)

    def test_builds_python_module_swift_cli_training_job_for_multigpu(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_stage2",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/workspace",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="stage2-multigpu",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            visual_aux_model_path="$STARVLA_ONEVL_VISUAL_AUX_DECODER",
            train_jsonl="$STARVLA_ONEVL_TRAIN_JSONL",
            swift_bin="$STARVLA_ONEVL_TRAINING_PYTHON",
            training_stage0_model_path="$STARVLA_ONEVL_STAGE0_CKPT",
            training_stage1_model_path="$STARVLA_ONEVL_STAGE1_CKPT",
            training_launch_mode="python_module_swift_cli",
            worker_gpu="4",
        )

        self.assertIn("TRAINING_LAUNCH_MODE=\"python_module_swift_cli\"", job.command)
        self.assertIn("swift_python_module", job.command)
        self.assertIn("-m swift.cli.main", job.command)
        self.assertIn("STARVLA_ONEVL_TRAINING_PYTHON", job.command)
        self.assertNotIn("unset NPROC_PER_NODE NNODES NODE_RANK", job.command)
        self.assertIn("onevl_training_recipe", job.command)
        self.assertIn("--worker_gpu", job.argv("dlc"))
        self.assertIn("4", job.argv("dlc"))

    def test_builds_train_all_job_with_dynamic_checkpoint_chain(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_all",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/workspace",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="all",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            visual_aux_model_path="$STARVLA_ONEVL_VISUAL_AUX_DECODER",
            train_jsonl="$STARVLA_ONEVL_TRAIN_JSONL",
            swift_bin="$STARVLA_ONEVL_TRAINING_PYTHON",
            training_image_root="$STARVLA_ONEVL_TRAIN_IMAGE_ROOT",
            training_batch_size=1,
            training_deepspeed="zero2_offload",
            training_launch_mode="direct_sft",
        )

        self.assertEqual(job.phase, "train_all")
        self.assertIn("latest_checkpoint()", job.command)
        self.assertIn("existing_checkpoint()", job.command)
        self.assertIn("[onevl-skip] stage0_sft reusing checkpoint", job.command)
        self.assertIn("[onevl-skip] stage1_aux_init reusing checkpoint", job.command)
        self.assertIn("[onevl-skip] stage2_e2e reusing checkpoint", job.command)
        self.assertIn("bash \"${RECIPE_DIR}/stage0/stage0_sft.sh\"", job.command)
        self.assertIn("STAGE0_CKPT=\"$(latest_checkpoint \"${WORK_DIR}/training/stage0_sft\")\"", job.command)
        self.assertIn("--stage0-model-path \"${STAGE0_CKPT}\"", job.command)
        self.assertIn("bash \"${RECIPE_DIR}/stage1/stage1_aux_init.sh\"", job.command)
        self.assertIn("STAGE1_CKPT=\"$(latest_checkpoint \"${WORK_DIR}/training/stage1_aux_init\")\"", job.command)
        self.assertIn("--stage1-model-path \"${STAGE1_CKPT}\"", job.command)
        self.assertIn("bash \"${RECIPE_DIR}/stage2/stage2_e2e.sh\"", job.command)
        self.assertIn("onevl_train_all_manifest.json", job.command)
        self.assertIn("swift_direct_sft", job.command)

    def test_builds_training_env_probe_job_for_cuda_runtime_diagnosis(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_env_probe",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/workspace",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="probe",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            swift_bin="$STARVLA_ONEVL_TRAINING_PYTHON",
            worker_gpu="1",
        )

        self.assertEqual(job.phase, "train_env_probe")
        self.assertIn("onevl_training_env_probe.jsonl", job.command)
        self.assertIn("torch_cuda_alloc", job.command)
        self.assertIn("import_bitsandbytes", job.command)
        self.assertIn("import_deepspeed", job.command)
        self.assertIn("import_swift_pipelines", job.command)
        self.assertIn("swift/cli/sft.py", job.command)
        self.assertIn("patch_onevl_upstream", job.command)
        self.assertIn("expected_fail", job.command)
        self.assertIn("STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT", job.command)
        self.assertIn("sitecustomize.py", job.command)
        self.assertIn("_metadata.version = _version", job.command)
        self.assertIn("keep_torch_compile", job.command)
        self.assertIn("$STARVLA_ONEVL_QWEN3VL_4B", job.command)

    def test_builds_full_reproduction_job_from_runner(self) -> None:
        job = build_onevl_dlc_job(
            phase="reproduce",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="full",
            model_path="$STARVLA_ONEVL_MODEL_PATH",
            manifest_path="$STARVLA_DWC_NAVSIM_MANIFEST",
            image_base_path="$STARVLA_ONEVL_IMAGE_BASE_PATH",
            navsim_ref_json="$STARVLA_ONEVL_NAVSIM_REF_JSON",
            qwen_model_path="$STARVLA_ONEVL_QWEN3VL_4B",
            visual_aux_model_path="$STARVLA_ONEVL_VISUAL_AUX_DECODER",
            train_jsonl="$STARVLA_ONEVL_TRAIN_JSONL",
            navsim_score_csv="$STARVLA_ONEVL_NAVSIM_SCORE_CSV",
            navsim_eval_command="python official_eval.py --input {navsim_eval_input} --csv {score_csv}",
            navsim_token_map_csv="$STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV",
            navsim_devkit_root="$NAVSIM_DEVKIT_ROOT",
            navsim_metric_cache="$NAVSIM_METRIC_CACHE",
            navsim_eval_python="$NAVSIM_EVAL_PYTHON",
            swift_bin="$STARVLA_ONEVL_SWIFT_BIN",
            worker_gpu="8",
        )

        self.assertEqual(job.phase, "reproduce")
        self.assertIn("onevl_reproduction_runner", job.command)
        self.assertIn("patch_onevl_upstream", job.command)
        self.assertIn("run_onevl_reproduction.sh", job.command)
        self.assertIn("STARVLA_ONEVL_NAVSIM_EVAL_COMMAND", job.command)
        self.assertIn("STARVLA_ONEVL_NAVSIM_SCORE_CSV", job.command)
        self.assertIn("STARVLA_ONEVL_NAVSIM_TOKEN_MAP_CSV", job.command)
        self.assertIn("NAVSIM_DEVKIT_ROOT", job.command)
        self.assertIn("NAVSIM_METRIC_CACHE", job.command)
        self.assertIn("NAVSIM_EVAL_PYTHON", job.command)
        self.assertIn("STARVLA_ONEVL_SWIFT_BIN", job.command)
        self.assertIn("STARVLA_ONEVL_USE_RUN_INFER", job.command)
        self.assertIn("third_party/onevl", job.command)
        self.assertIn("third_party/onevl_training", job.command)

    def test_dlc_argv_uses_pytorchjob_resource_fields(self) -> None:
        job = build_onevl_dlc_job(
            phase="infer",
            workspace_id="workspace-test",
            resource_id="quota",
            image="image",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="/code",
            output_root="/outputs",
            suffix="argv",
            model_path="/model",
            manifest_path="/manifest.jsonl",
            image_base_path="/images",
            navsim_ref_json="/ref.json",
            worker_gpu="1",
        )

        argv = job.argv("/path/dlc")
        self.assertEqual(argv[:3], ["/path/dlc", "submit", "pytorchjob"])
        self.assertIn("--worker_gpu", argv)
        self.assertIn("1", argv)
        self.assertIn("--command", argv)
        self.assertIn(job.command, argv)

    def test_dlc_argv_omits_empty_aimaster_args(self) -> None:
        job = build_onevl_dlc_job(
            phase="train_env_probe",
            workspace_id="workspace-test",
            resource_id="quota",
            image="image",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/workspace",
            code_root="/code",
            output_root="/outputs",
            suffix="probe",
            swift_bin="/venv/bin/python",
            aimaster_args="",
        )

        self.assertNotIn("--aimaster_args", job.argv("/path/dlc"))

    def test_extracts_job_id_from_dlc_table_output(self) -> None:
        stdout = """
+------------------+--------------------------------------+
|      JobId       |              RequestId               |
+------------------+--------------------------------------+
| dlc_example_job | 35202948-52C3-5569-A5A3-AAEB0249D9B8 |
+------------------+--------------------------------------+
"""

        self.assertEqual(_extract_job_id(stdout), "dlc_example_job")


if __name__ == "__main__":
    unittest.main()
