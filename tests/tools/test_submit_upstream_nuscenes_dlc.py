import json
import tempfile
import unittest
from pathlib import Path

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE
from starVLA.tools.submit_upstream_nuscenes_dlc import (
    FORMAT_VERSION,
    build_upstream_nuscenes_job,
    main,
    materialize_command_script,
)


class SubmitUpstreamNuscenesDlcTest(unittest.TestCase):
    def test_builds_autovla_full_command_with_upstream_data_sft_and_eval_gates(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="autovla",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_AUTOVLA_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_AUTOVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="test",
        )

        self.assertEqual(job.algorithm, "autovla")
        self.assertIn("starvla-upstream-autovla-nusc-test", job.display_name)
        self.assertTrue(job.command.startswith("set -eu\n"))
        self.assertNotIn("pipefail", job.command)
        self.assertIn("third_party/autovla", job.command)
        self.assertIn("tools/preprocessing/nusc_sample_generation.py", job.command)
        self.assertIn("tools/action_token/action_token_cluster.py", job.command)
        self.assertIn("tools/run_sft.py", job.command)
        self.assertIn("tools/eval/nusc_eval.py", job.command)
        self.assertIn("AUTOVLA_PHASE=full", job.command)
        self.assertIn("Qwen2.5-VL-3B-Instruct", job.command)
        self.assertIn("nusc_eval_seg", job.command)
        self.assertIn("agent_vocab.pkl", job.command)
        self.assertIn("STARVLA_AUTOVLA_SFT_SAVE_DIR", job.command)
        self.assertIn('RUNTIME_SHIMS="$WORK_DIR/starvla_runtime_shims"', job.command)
        self.assertIn('export PYTHONPATH="$RUNTIME_SHIMS:$ALG_ROOT:$ALG_ROOT/navsim:', job.command)
        self.assertIn("wrote StarVLA AutoVLA minimal nuplan shim", job.command)
        self.assertIn("patched optional PDM reward import for SFT", job.command)
        self.assertIn("patched action_token_cluster lightning seed fallback", job.command)
        self.assertIn("patched Kdisk empty-candidate guard", job.command)
        self.assertIn("padded action codebook to N=", job.command)
        self.assertIn("patched run_sft save_dir override", job.command)
        self.assertIn("patched run_sft PPU DDP trainer strategy", job.command)
        self.assertIn("STARVLA_AUTOVLA_LIGHTNING_STRATEGY", job.command)
        self.assertIn("STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS", job.command)
        self.assertIn('filename="step={step}"', job.command)
        self.assertIn("every_n_train_steps=int(os.environ.get", job.command)
        self.assertIn("gradient checkpointing disabled for PPU DDP compatibility", job.command)
        self.assertIn("qwen2.5-vl-3B-nusc-sft-eval.yaml", job.command)
        self.assertIn("json_rows", job.command)
        self.assertIn("pytorch_lightning", job.command)
        self.assertIn("qwen_vl_utils", job.command)
        self.assertIn("nuplan", job.command)
        self.assertIn("forbidden final checkpoint present", job.command)
        self.assertIn("nusc_planning_table.txt", job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("AutoVLACompat", job.command)

    def test_builds_autovla_data_phase_without_training_or_eval(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="autovla_data",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_AUTOVLA_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_AUTOVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
            worker_gpu="1",
        )

        self.assertEqual(job.algorithm, "autovla_data")
        self.assertIn("starvla-upstream-autovla-data-nusc-r1", job.display_name)
        self.assertIn("autovla_nuscenes_data_upstream_r1", job.run_id)
        self.assertIn("AUTOVLA_PHASE=data", job.command)
        self.assertIn("nusc_sample_generation.py --nuscenes_path", job.command)
        self.assertIn("action_token_cluster.py --data_path", job.command)
        self.assertIn("[autovla-done] data prep finished", job.command)
        self.assertNotIn("tools/run_sft.py --config", job.command)
        self.assertNotIn("tools/eval/nusc_eval.py --config", job.command)

    def test_builds_autovla_sft_phase_requiring_existing_data(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="autovla_sft",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_AUTOVLA_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_AUTOVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
        )

        self.assertEqual(job.algorithm, "autovla_sft")
        self.assertIn("starvla-upstream-autovla-sft-nusc-r1", job.display_name)
        self.assertIn("AUTOVLA_PHASE=sft", job.command)
        self.assertIn("DATA_RUN_ID", job.command)
        self.assertIn("autovla_nuscenes_data_upstream_${RUN_ID#autovla_nuscenes_sft_upstream_}", job.command)
        self.assertIn("wait_for_autovla_data_ready", job.command)
        self.assertIn("STARVLA_AUTOVLA_WAIT_SECONDS", job.command)
        self.assertIn(":-14400", job.command)
        self.assertIn("STARVLA_AUTOVLA_MIN_TRAIN_JSON", job.command)
        self.assertIn("STARVLA_AUTOVLA_MIN_VAL_JSON", job.command)
        self.assertIn(":-19000", job.command)
        self.assertIn(":-5000", job.command)
        self.assertIn("int(os.environ['AUTOVLA_MIN_TRAIN_JSON'])", job.command)
        self.assertIn("int(os.environ['AUTOVLA_MIN_VAL_JSON'])", job.command)
        self.assertIn("TrajectorySampling", job.command)
        self.assertIn("optional PDM reward import for SFT", job.command)
        self.assertIn("minimal nuplan shim does not provide map APIs", job.command)
        self.assertIn('precision="bf16-mixed"', job.command)
        self.assertIn('if [ "${STARVLA_AUTOVLA_NUM_GPUS}" = "1" ]; then', job.command)
        self.assertIn('STARVLA_AUTOVLA_LIGHTNING_STRATEGY="${STARVLA_AUTOVLA_LIGHTNING_STRATEGY:-auto}"', job.command)
        self.assertIn('ddp_find_unused_parameters_true', job.command)
        self.assertIn('STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS="${STARVLA_AUTOVLA_EVERY_N_TRAIN_STEPS:-500}"', job.command)
        self.assertIn("ModelCheckpoint marker not found", job.command)
        self.assertIn("[autovla-wait] data artifacts ready", job.command)
        self.assertIn('check_dir "$TRAIN_JSON_DIR"', job.command)
        self.assertIn('check_file "$CODEBOOK_PATH"', job.command)
        self.assertIn("tools/run_sft.py --config", job.command)
        self.assertNotIn("nusc_sample_generation.py --nuscenes_path", job.command)
        self.assertNotIn("tools/eval/nusc_eval.py --config", job.command)

    def test_autovla_sft_can_pin_existing_data_run(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="autovla_sft",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_AUTOVLA_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_AUTOVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r2",
            worker_gpu="1",
            autovla_data_run_id="autovla_nuscenes_data_upstream_r1",
        )

        self.assertIn('DATA_RUN_ID="${STARVLA_AUTOVLA_DATA_RUN_ID:-autovla_nuscenes_data_upstream_r1}"', job.command)
        self.assertIn('export STARVLA_AUTOVLA_NUM_GPUS=1', job.command)
        self.assertIn('STARVLA_AUTOVLA_LIGHTNING_STRATEGY="${STARVLA_AUTOVLA_LIGHTNING_STRATEGY:-auto}"', job.command)
        self.assertIn("autovla_nuscenes_sft_upstream_r2", job.run_id)

    def test_builds_autovla_eval_phase_requiring_checkpoint_and_segmentation(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="autovla_eval",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_AUTOVLA_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_AUTOVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
        )

        self.assertEqual(job.algorithm, "autovla_eval")
        self.assertIn("starvla-upstream-autovla-eval-nusc-r1", job.display_name)
        self.assertIn("AUTOVLA_PHASE=eval", job.command)
        self.assertIn("SFT_RUN_ID", job.command)
        self.assertIn("autovla_nuscenes_sft_upstream_${RUN_ID#autovla_nuscenes_eval_upstream_}", job.command)
        self.assertIn('"$SFT_WORK_DIR/sft"', job.command)
        self.assertIn('check_file "$CHECKPOINT_PATH"', job.command)
        self.assertIn('check_dir "$SEG_DATA_PATH"', job.command)
        self.assertIn("nusc_planning_table.txt", job.command)
        self.assertNotIn("nusc_sample_generation.py --nuscenes_path", job.command)
        self.assertNotIn("tools/run_sft.py --config", job.command)

    def test_autovla_eval_can_pin_sft_run_and_checkpoint(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="autovla_eval",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_AUTOVLA_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_AUTOVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r5_step500",
            autovla_data_run_id="autovla_nuscenes_data_upstream_r1",
            autovla_sft_run_id="autovla_nuscenes_sft_upstream_r5",
            autovla_checkpoint_path="/outputs/autovla_nuscenes_sft_upstream_r5/sft/step=step=500.ckpt",
        )

        self.assertIn('DATA_RUN_ID="${STARVLA_AUTOVLA_DATA_RUN_ID:-autovla_nuscenes_data_upstream_r1}"', job.command)
        self.assertIn('SFT_RUN_ID="${STARVLA_AUTOVLA_SFT_RUN_ID:-autovla_nuscenes_sft_upstream_r5}"', job.command)
        self.assertIn('CHECKPOINT_PATH="${STARVLA_AUTOVLA_CHECKPOINT:-/outputs/autovla_nuscenes_sft_upstream_r5/sft/step=step=500.ckpt}"', job.command)
        self.assertIn("autovla_nuscenes_eval_upstream_r5_step500", job.run_id)

    def test_builds_colavla_upstream_command_with_strict_artifact_gates(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla",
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
            suffix="test",
        )

        self.assertEqual(job.algorithm, "colavla")
        self.assertIn("starvla-upstream-colavla-nusc-test", job.display_name)
        self.assertTrue(job.command.startswith("set -eu\n"))
        self.assertNotIn("pipefail", job.command)
        self.assertIn("third_party/colavla", job.command)
        self.assertIn("tools/train.py", job.command)
        self.assertIn(f'CFG="$ALG_ROOT/{COLAVLA_NUSCENES_RECIPE.config_path}"', job.command)
        self.assertIn("colavla_epoch10_msarplv2_ms6_seqformer", job.command)
        self.assertIn('PATCHED_CFG="$ALG_ROOT/projects/configs/${RUN_ID}_starvla_dwc.py"', job.command)
        self.assertIn('PATCHED_CFG_EVIDENCE="$WORK_DIR/colavla_starvla_dwc.py"', job.command)
        self.assertIn('SOURCE_MANIFEST="$ROOT/starvla_upstream_source_manifest.json"', job.command)
        self.assertIn('export STARVLA_REQUIRE_UPSTREAM_SOURCE_MANIFEST="${STARVLA_REQUIRE_UPSTREAM_SOURCE_MANIFEST:-1}"', job.command)
        self.assertIn('check_file "$SOURCE_MANIFEST"', job.command)
        self.assertIn('source manifest algorithm mismatch', job.command)
        self.assertIn('source manifest private path violations', job.command)
        self.assertIn('[colavla-source] manifest ok', job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("ColaVLACompat", job.command)
        self.assertIn("pretrain_weights/merge_trajproj.pth", job.command)
        self.assertIn("export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR RUNTIME_SHIMS", job.command)
        self.assertIn("pretrain_weights/pretrain_qformer/config.json", job.command)
        self.assertIn("pretrain_weights/pretrain_qformer/pytorch_model-00001-of-00002.bin", job.command)
        self.assertIn("pretrain_weights/pretrain_qformer/pytorch_model-00002-of-00002.bin", job.command)
        self.assertIn("pretrain_weights/traj_queries.pt", job.command)
        self.assertIn("data_files/nuscenes3d_occ_ego_temporal_infos_train_classv3.pkl", job.command)
        self.assertIn('check_file "$ARTIFACT_ROOT/data_files/data_dict_subset_B_train.pkl"', job.command)
        self.assertIn('check_file "$ARTIFACT_ROOT/data_files/data_dict_subset_B_val.pkl"', job.command)
        self.assertIn("lane_path=data_root + 'data_dict_subset_B_train.pkl'", job.command)
        self.assertIn("lane_anno_file=data_root + 'data_dict_subset_B_val.pkl'", job.command)
        self.assertIn("val/test dataset marker not found for lane paths", job.command)
        self.assertNotIn("expected 2 val/test dataset markers", job.command)
        self.assertIn('check_dir "$ALG_ROOT/OpenLane-V2/openlanev2"', job.command)
        self.assertIn('check_dir "$OPENLANE_DEPS/ortools"', job.command)
        self.assertIn('COLAVLA_DEPS="$ARTIFACT_ROOT/colavla_python_deps"', job.command)
        self.assertIn('check_dir "$COLAVLA_DEPS/transformers"', job.command)
        self.assertIn('export PYTHONPATH="$RUNTIME_SHIMS:$COLAVLA_DEPS:$OPENLANE_DEPS:', job.command)
        self.assertIn("StarVLA Py3.12 OR-Tools shim", job.command)
        self.assertIn("AddArcWithCapacityAndUnitCost =", job.command)
        self.assertIn("set_node_supply", job.command)
        self.assertIn("LoadAnnoatationPUREQA", job.command)
        self.assertIn("StarVLA PUREQA lazy-artifact patch", job.command)
        self.assertIn("StarVLA matplotlib seaborn style fallback", job.command)
        self.assertIn("StarVLA Shapely2 polygon geoms compatibility", job.command)
        self.assertIn("StarVLA Shapely2 line geoms compatibility", job.command)
        self.assertIn("patched planning eval Shapely2/matplotlib compatibility", job.command)
        self.assertNotIn('check_file "$ARTIFACT_ROOT/data_files/lane_obj_train.pkl"', job.command)
        self.assertNotIn('check_file "$ARTIFACT_ROOT/data_files/ego_mlp_train_dict.pkl"', job.command)
        self.assertNotIn('check_file "$ARTIFACT_ROOT/data_files/rep_combined_ids_k6.npy"', job.command)
        self.assertNotIn('check_file "$ARTIFACT_ROOT/data_files/repres_c8_k6_classv3.npy"', job.command)
        self.assertIn("forbidden final checkpoint present", job.command)
        self.assertIn("final_weights/colavla_iter8790.pth", job.command)
        self.assertIn("cfg.get('load_from', None) != 'ckpts/merge_trajproj.pth'", job.command)
        self.assertIn("if os.environ.get('COLAVLA_PHASE') == 'overfit':", job.command)
        self.assertIn("minimum = int(os.environ['STARVLA_COLAVLA_MIN_DATASET_SIZE'])", job.command)
        self.assertIn("if len(ds) < minimum", job.command)
        self.assertNotIn("from mmdet.models import build_detector", job.command)
        self.assertNotIn("build_detector(cfg.model", job.command)
        self.assertNotIn("[colavla-gate] model", job.command)
        self.assertIn("STARVLA_COLAVLA_NUM_GPUS=16", job.command)
        self.assertIn('export STARVLA_COLAVLA_DISABLE_FLASH_ATTN="${STARVLA_COLAVLA_DISABLE_FLASH_ATTN:-1}"', job.command)
        self.assertIn("flash_attn=True", job.command)
        self.assertIn("flash_attn=False", job.command)
        self.assertIn("StarVLA PPU compatibility disables flash-attn", job.command)
        self.assertIn("StarVLA PPU compatibility disables flash-attn import in attention.py", job.command)
        self.assertIn("StarVLA PPU compatibility disables upstream flash_attn=True call sites", job.command)
        self.assertIn("flash-attn import disabled or unavailable", job.command)
        self.assertIn("patched flash-attn PPU compatibility overlay", job.command)
        self.assertIn("StarVLA LLaMA causal-mask compatibility v3", job.command)
        self.assertIn("_update_causal_mask", job.command)
        self.assertIn("position_fallback", job.command)
        self.assertIn("legacy create_causal_mask block not found", job.command)
        self.assertIn("starvla_position_embeddings", job.command)
        self.assertIn("patched LLaMA attention-mask compatibility", job.command)
        self.assertIn("CustomParameterizeLane", job.command)
        self.assertIn("method='bezier_Endpointfixed'", job.command)
        self.assertIn("train lane parameterization marker not found", job.command)
        self.assertIn('results["ann_info"]["lane_pts"] = para_centerlines', job.command)
        self.assertIn("patched lane parameterization ann_info sync", job.command)
        self.assertIn('export STARVLA_COLAVLA_DISABLE_OPTIONAL_CUDA_EXTS="${STARVLA_COLAVLA_DISABLE_OPTIONAL_CUDA_EXTS:-1}"', job.command)
        self.assertIn('metadata_funcs = {"get_compiler_version", "get_compiling_cuda_version"}', job.command)
        self.assertIn('if name == "_ext" and func_name in metadata_funcs:', job.command)
        self.assertIn('return f"unavailable ({error})"', job.command)
        self.assertIn('STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK="${STARVLA_MMCV_EXT_FOCAL_LOSS_FALLBACK:-1}"', job.command)
        self.assertIn("StarVLA PPU fallback for missing MMCV focal-loss extension", job.command)
        self.assertIn("patched focal loss PyTorch fallback for missing mmcv._ext", job.command)
        self.assertIn("StarVLA PPU optional CUDA extension guard", job.command)
        self.assertIn("disabled PEFT bitsandbytes CUDA extension path", job.command)
        self.assertIn("_starvla_colavla_disable_optional_cuda_extensions()", job.command)
        self.assertIn("StarVLA Py3.12 NumPy bool alias patch", job.command)
        self.assertIn("patched NumPy np.bool compatibility", job.command)
        self.assertIn("StarVLA lazy debug import for training workers", job.command)
        self.assertIn("patched lazy ipdb debug import", job.command)
        self.assertIn("ipdb.set_trace ignored by StarVLA runtime shim", job.command)
        self.assertIn("starvla_colavla_nan_guard.py", job.command)
        self.assertIn("StarVLAFiniteLossHook", job.command)
        self.assertIn("colavla_nonfinite_iter_", job.command)
        self.assertIn("_batch_summary", job.command)
        self.assertIn("wrote non-finite debug artifact", job.command)
        self.assertIn("non-finite loss detected", job.command)
        self.assertIn(
            'non-finite loss detected at iter {runner.iter + 1}: {name}={value}")\\n\',\n    encoding',
            job.command,
        )
        self.assertIn("fail fast on non-finite train losses", job.command)
        self.assertIn('export PYTHONPATH="$RUNTIME_SHIMS:$COLAVLA_DEPS:', job.command)
        self.assertIn('export STARVLA_COLAVLA_TRACE_LOAD_MODEL="${STARVLA_COLAVLA_TRACE_LOAD_MODEL:-1}"', job.command)
        self.assertIn("before llava from_pretrained fp16", job.command)
        self.assertIn("patched load_model stage trace", job.command)
        self.assertIn('mkdir -p "$ROOT/third_party" "$ALG_ROOT/ckpts" "$ALG_ROOT/data" "$WORK_DIR" "$WORK_DIR/torchrun_logs"', job.command)
        self.assertIn("[colavla-env] MLP_WORKER_NUM=", job.command)
        self.assertIn("[colavla-env] CUDA_VISIBLE_DEVICES=", job.command)
        self.assertIn('free -h || true', job.command)
        self.assertIn('--log-dir "$WORK_DIR/torchrun_logs"', job.command)
        self.assertIn("--redirects 3", job.command)
        self.assertIn("--tee 3", job.command)
        self.assertIn("mmdetection3d-1.0.0rc6", job.command)
        self.assertIn("mmcv-1.7.2", job.command)
        self.assertIn('ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"', job.command)

    def test_builds_colavla_eval_with_upstream_format_and_l2_metric_protocol(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla_eval",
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
            suffix="r18_iter2000",
            worker_gpu="4",
            colavla_train_run_id="colavla_nuscenes_upstream_r18",
            colavla_checkpoint_path="$STARVLA_DWC_OUTPUT_ROOT/colavla_nuscenes_upstream_r18/iter_2000.pth",
        )

        self.assertEqual(job.algorithm, "colavla_eval")
        self.assertIn("starvla-upstream-colavla-eval-nusc-r18_iter2000", job.display_name)
        self.assertIn("COLAVLA_PHASE=eval", job.command)
        self.assertIn("TRAIN_RUN_ID=", job.command)
        self.assertIn("colavla_nuscenes_upstream_r18", job.command)
        self.assertIn("EVAL_CKPT=", job.command)
        self.assertIn("iter_2000.pth", job.command)
        self.assertIn('if [ "$COLAVLA_PHASE" = "eval" ]; then check_file "$EVAL_CKPT"; fi', job.command)
        self.assertIn("tools/test.py", job.command)
        self.assertIn('"$EVAL_CKPT"', job.command)
        self.assertIn("--format-only", job.command)
        self.assertIn('rm -rf "$ALG_ROOT/results_planning/$RUN_ID"', job.command)
        self.assertIn("evaluation/eval_planning_pkl.py", job.command)
        self.assertIn('--base_path="$NUSCENES_ROOT"', job.command)
        self.assertIn(
            '--anno_path="$ARTIFACT_ROOT/data_files/nuscenes3d_occ_ego_temporal_infos_val_classv3.pkl"',
            job.command,
        )
        self.assertIn(
            'ln -sfn "$ARTIFACT_ROOT/data_files/data_dict_subset_B_val.pkl" "$ALG_ROOT/data/nuscenes/data_dict_sample.pkl"',
            job.command,
        )
        self.assertIn("test_marker = (", job.command)
        self.assertIn("test_replacement = (", job.command)
        self.assertIn('--pred_path="results_planning/$RUN_ID/vla_results"', job.command)
        self.assertIn("--eval_classification", job.command)
        self.assertIn('PRED_SUMMARY="$WORK_DIR/colavla_prediction_summary.json"', job.command)
        self.assertIn("nonfinite_files", job.command)
        self.assertIn("non-finite trajectory predictions", job.command)
        self.assertIn('> "$WORK_DIR/colavla_planning_eval.txt"', job.command)
        self.assertIn('check_file "$WORK_DIR/colavla_planning_eval.txt"', job.command)
        self.assertIn("colavla_metric_summary.json", job.command)
        self.assertIn("non-finite metric", job.command)
        self.assertIn('STARVLA_COLAVLA_EVAL_MAX_MEAN_L2="${STARVLA_COLAVLA_EVAL_MAX_MEAN_L2:-1.5}"', job.command)
        self.assertIn('STARVLA_COLAVLA_EVAL_MAX_L2_3S="${STARVLA_COLAVLA_EVAL_MAX_L2_3S:-2.0}"', job.command)
        self.assertIn("mean_l2 gate failed", job.command)
        self.assertIn("l2_3s gate failed", job.command)
        self.assertIn("metric_gate_passed", job.command)
        self.assertLess(
            job.command.index("summary_path.write_text(json.dumps(metrics"),
            job.command.index("raise SystemExit('[colavla-error] ' + '; '.join(gate_failures))"),
        )
        self.assertNotIn('| tee "$WORK_DIR/colavla_planning_eval.txt"', job.command)
        self.assertIn("colavla_planning_eval.txt", job.command)
        self.assertIn("dataset_cfg = cfg.data.val", job.command)
        self.assertIn("--nproc_per_node 4", job.command)
        self.assertIn("if 'seaborn-v0_8-whitegrid' not in text:", job.command)
        self.assertIn("polygon_iter = list(polygons.geoms)", job.command)
        self.assertNotIn("tools/train.py \"$PATCHED_CFG\"", job.command)
        self.assertNotIn("[colavla-train] launching", job.command)

    def test_colavla_eval_can_explicitly_allow_released_checkpoint_only_for_metric_sanity(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla_eval",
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
            suffix="released_ckpt_eval",
            worker_gpu="8",
            colavla_checkpoint_path="$STARVLA_DWC_COLAVLA_ARTIFACT_ROOT/final_weights/colavla_iter8790.pth",
            colavla_allow_released_eval_checkpoint=True,
        )

        self.assertIn("released final checkpoint allowed only for evaluator/L2 sanity", job.command)
        self.assertNotIn('check_absent "$ARTIFACT_ROOT/final_weights/colavla_iter8790.pth"', job.command)
        self.assertNotIn('check_absent "$ALG_ROOT/ckpts/colavla_iter8790.pth"', job.command)
        self.assertIn("must not be reported as StarVLA training evidence", job.claim_boundary)
        self.assertIn("colavla_iter8790.pth", job.command)
        self.assertIn("--format-only", job.command)
        self.assertNotIn("[colavla-train] launching", job.command)

    def test_builds_colavla_overfit_with_train_equals_eval_subset_and_l2_gate(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla_overfit",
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
            suffix="overfit32",
            worker_gpu="4",
        )

        self.assertEqual(job.algorithm, "colavla_overfit")
        self.assertIn("starvla-upstream-colavla-overfit-nusc-overfit32", job.display_name)
        self.assertIn("COLAVLA_PHASE=overfit", job.command)
        self.assertIn('export STARVLA_COLAVLA_OVERFIT=1', job.command)
        self.assertIn('STARVLA_COLAVLA_OVERFIT_SIZE="${STARVLA_COLAVLA_OVERFIT_SIZE:-32}"', job.command)
        self.assertIn('STARVLA_COLAVLA_BATCH_SIZE="${STARVLA_COLAVLA_BATCH_SIZE:-1}"', job.command)
        self.assertIn('STARVLA_COLAVLA_WORKERS_PER_GPU="${STARVLA_COLAVLA_WORKERS_PER_GPU:-0}"', job.command)
        self.assertIn('STARVLA_COLAVLA_MAX_ITERS="${STARVLA_COLAVLA_MAX_ITERS:-2000}"', job.command)
        self.assertIn('STARVLA_COLAVLA_EVAL_INTERVAL="${STARVLA_COLAVLA_EVAL_INTERVAL:-2001}"', job.command)
        self.assertIn('STARVLA_COLAVLA_CHECKPOINT_INTERVAL="${STARVLA_COLAVLA_CHECKPOINT_INTERVAL:-100}"', job.command)
        self.assertIn('STARVLA_COLAVLA_LR_SCALE="${STARVLA_COLAVLA_LR_SCALE:-0.5}"', job.command)
        self.assertIn('STARVLA_COLAVLA_GRAD_CLIP="${STARVLA_COLAVLA_GRAD_CLIP:-10}"', job.command)
        self.assertIn('rm -f "$ROOT/third_party/mmdetection3d"', job.command)
        self.assertIn('rm -f "$ALG_ROOT/ckpts/$ckpt_link"', job.command)
        self.assertIn("nuscenes3d_occ_ego_temporal_infos_overfit_train.pkl", job.command)
        self.assertIn("nuscenes3d_occ_ego_temporal_infos_overfit_val.pkl", job.command)
        self.assertIn("starvla_overfit_train_equals_val", job.command)
        self.assertIn("mask.size > 0 and bool(mask.all())", job.command)
        self.assertIn('lane_key = info.get("lane_info")', job.command)
        self.assertIn("has_key(lane, lane_key)", job.command)
        self.assertIn("tools/train.py", job.command)
        self.assertIn("tools/test.py", job.command)
        self.assertIn("[colavla-overfit-gate] prediction_count=", job.command)
        self.assertIn("too few planning prediction pkl files", job.command)
        self.assertIn("colavla_overfit_planning_eval.txt", job.command)
        self.assertIn("colavla_overfit_metric_summary.json", job.command)
        self.assertIn("STARVLA_COLAVLA_OVERFIT_MAX_L2_3S", job.command)
        self.assertIn("l2_3s gate failed", job.command)
        self.assertIn('--anno_path="$STARVLA_COLAVLA_OVERFIT_VAL_INFO"', job.command)
        self.assertIn("batch_size = int(__import__('os').environ.get('STARVLA_COLAVLA_BATCH_SIZE', '2'))", job.command)
        self.assertIn("train_sample_count = int(__import__('os').environ.get('STARVLA_COLAVLA_TRAIN_SAMPLE_COUNT', '28130'))", job.command)
        self.assertIn("STARVLA_COLAVLA_MAX_ITERS", job.command)
        self.assertIn("STARVLA_COLAVLA_CHECKPOINT_INTERVAL", job.command)
        self.assertIn("--nproc_per_node 4", job.command)

    def test_colavla_overfit_can_render_single_process_diagnostic(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla_overfit",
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
            suffix="overfit32",
            worker_gpu="1",
        )

        self.assertIn('"$ENV/bin/python" tools/train.py "$PATCHED_CFG"', job.command)
        self.assertIn('"$ENV/bin/python" -m torch.distributed.run --nproc_per_node 1', job.command)
        self.assertIn('tools/test.py "$PATCHED_CFG" "$EVAL_CKPT" --launcher pytorch --format-only', job.command)
        self.assertNotIn("--launcher pytorch --work-dir", job.command)

    def test_colavla_overfit_accepts_explicit_diagnostic_hyperparams(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla_overfit",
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
            suffix="overfit32_lr01_i600",
            worker_gpu="1",
            colavla_lr_scale="0.1",
            colavla_grad_clip="5",
            colavla_max_iters="600",
            colavla_overfit_size="1",
        )

        self.assertIn('STARVLA_COLAVLA_LR_SCALE="${STARVLA_COLAVLA_LR_SCALE:-0.1}"', job.command)
        self.assertIn('STARVLA_COLAVLA_GRAD_CLIP="${STARVLA_COLAVLA_GRAD_CLIP:-5}"', job.command)
        self.assertIn('STARVLA_COLAVLA_MAX_ITERS="${STARVLA_COLAVLA_MAX_ITERS:-600}"', job.command)
        self.assertIn('STARVLA_COLAVLA_OVERFIT_SIZE="${STARVLA_COLAVLA_OVERFIT_SIZE:-1}"', job.command)
        self.assertIn('FINAL_CKPT="$WORK_DIR/iter_${STARVLA_COLAVLA_MAX_ITERS}.pth"', job.command)

    def test_colavla_can_render_upstream_two_node_layout(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla",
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
            suffix="test",
            worker_count="2",
            worker_gpu="8",
            worker_cpu="88",
            worker_memory="850Gi",
            worker_shared_memory="800Gi",
        )

        argv = job.argv("/path/to/dlc")

        self.assertEqual(job.worker_count, "2")
        self.assertIn("--workers", argv)
        self.assertEqual(argv[argv.index("--workers") + 1], "2")
        self.assertEqual(argv[argv.index("--worker_gpu") + 1], "8")
        self.assertEqual(argv[argv.index("--worker_cpu") + 1], "88")
        self.assertEqual(argv[argv.index("--worker_memory") + 1], "850Gi")
        self.assertIn("STARVLA_COLAVLA_NUM_GPUS=8", job.command)
        self.assertIn("--nproc_per_node 8", job.command)
        self.assertIn('--nnodes "${MLP_WORKER_NUM:-1}"', job.command)
        self.assertIn('--node_rank "${MLP_ROLE_INDEX:-0}"', job.command)
        self.assertIn('--log-dir "$WORK_DIR/torchrun_logs"', job.command)

    def test_colavla_four_gpu_jobs_use_ppu_stability_defaults(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla",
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
            suffix="test",
            worker_gpu="4",
        )

        self.assertIn("STARVLA_COLAVLA_NUM_GPUS=4", job.command)
        self.assertIn('export STARVLA_COLAVLA_LR_SCALE="${STARVLA_COLAVLA_LR_SCALE:-0.05}"', job.command)
        self.assertIn('export STARVLA_COLAVLA_GRAD_CLIP="${STARVLA_COLAVLA_GRAD_CLIP:-1}"', job.command)
        self.assertIn("configurable LR scale from upstream 16-GPU recipe", job.command)
        self.assertIn("configurable grad clip", job.command)

    def test_colavla_accepts_explicit_early_metric_gate_intervals(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla",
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
            suffix="early_gate",
            worker_gpu="4",
            colavla_max_iters="600",
            colavla_eval_interval="500",
            colavla_checkpoint_interval="500",
        )

        self.assertIn('STARVLA_COLAVLA_MAX_ITERS="${STARVLA_COLAVLA_MAX_ITERS:-600}"', job.command)
        self.assertIn('STARVLA_COLAVLA_EVAL_INTERVAL="${STARVLA_COLAVLA_EVAL_INTERVAL:-500}"', job.command)
        self.assertIn(
            'STARVLA_COLAVLA_CHECKPOINT_INTERVAL="${STARVLA_COLAVLA_CHECKPOINT_INTERVAL:-500}"',
            job.command,
        )
        self.assertIn(
            'else export STARVLA_COLAVLA_MIN_PREDICTIONS="${STARVLA_COLAVLA_MIN_PREDICTIONS:-5000}"; '
            'export STARVLA_COLAVLA_MAX_ITERS="${STARVLA_COLAVLA_MAX_ITERS:-600}"; '
            'export STARVLA_COLAVLA_EVAL_INTERVAL="${STARVLA_COLAVLA_EVAL_INTERVAL:-500}";',
            job.command,
        )
        self.assertIn("STARVLA_COLAVLA_MAX_ITERS STARVLA_COLAVLA_EVAL_INTERVAL", job.command)
        self.assertIn("[colavla-gate] runner", job.command)
        self.assertIn("runner max_iters mismatch", job.command)
        self.assertIn("eval interval mismatch", job.command)
        self.assertIn("checkpoint interval mismatch", job.command)

    def test_colavla_train_can_resume_from_starvla_checkpoint(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla",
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
            suffix="resume_iter1000",
            worker_gpu="4",
            colavla_resume_from="$STARVLA_DWC_OUTPUT_ROOT/r30/iter_1000.pth",
            colavla_max_iters="3000",
            colavla_eval_interval="999999",
            colavla_checkpoint_interval="1000",
        )

        self.assertIn('RESUME_CKPT="${STARVLA_COLAVLA_RESUME_FROM:-\\$STARVLA_DWC_OUTPUT_ROOT/r30/iter_1000.pth}"', job.command)
        self.assertIn('if [ "$COLAVLA_PHASE" = "train" ] && [ -n "$RESUME_CKPT" ]; then check_file "$RESUME_CKPT"; fi', job.command)
        self.assertIn('[colavla-gate] resume_from_env', job.command)
        self.assertIn('[colavla-train] resume_from=$RESUME_CKPT', job.command)
        self.assertIn('tools/train.py "$PATCHED_CFG" --resume-from "$RESUME_CKPT"', job.command)
        self.assertIn('STARVLA_COLAVLA_EVAL_INTERVAL="${STARVLA_COLAVLA_EVAL_INTERVAL:-999999}"', job.command)
        self.assertIn('STARVLA_COLAVLA_CHECKPOINT_INTERVAL="${STARVLA_COLAVLA_CHECKPOINT_INTERVAL:-1000}"', job.command)

    def test_builds_fsdrive_upstream_command_with_data_and_training_gates(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="fsdrive",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_FSDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_FSDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="test",
        )

        self.assertEqual(job.algorithm, "fsdrive")
        self.assertIn("starvla-upstream-fsdrive-nusc-test", job.display_name)
        self.assertTrue(job.command.startswith("set -eu\n"))
        self.assertNotIn("pipefail", job.command)
        self.assertIn("third_party/fsdrive", job.command)
        self.assertIn("LLaMA-Factory", job.command)
        self.assertIn("MoVQGAN/pretrain_data.py", job.command)
        self.assertIn("MoVQGAN/sft_data.py", job.command)
        self.assertIn("create_data/pretrain_data.py", job.command)
        self.assertIn("create_data/sft_data.py --split train", job.command)
        self.assertIn("create_data/sft_data.py --split val", job.command)
        self.assertIn("llamafactory.cli train", job.command)
        self.assertIn("pretrain_starvla_dwc.yaml", job.command)
        self.assertIn("sft_starvla_dwc.yaml", job.command)
        self.assertIn("movqgan/movqgan_270M.ckpt", job.command)
        self.assertIn("STARVLA_FSDRIVE_MOVQGAN_CKPT", job.command)
        self.assertIn("vad_nuscenes_infos_temporal_train.pkl", job.command)
        self.assertIn("vad_nuscenes_infos_temporal_val.pkl", job.command)
        self.assertIn("cached_nuscenes_info.pkl", job.command)
        self.assertIn("gt_traj.pkl", job.command)
        self.assertIn("gt_traj_mask.pkl", job.command)
        self.assertIn("uniad_gt_seg.pkl", job.command)
        self.assertIn("stp3_gt_seg.pkl", job.command)
        self.assertIn('LF_DEPS="$ARTIFACT_ROOT/llamafactory_python_deps"', job.command)
        self.assertIn('check_dir "$LF_DEPS/transformers"', job.command)
        self.assertIn('export PYTHONPATH="$LF_DEPS:$LF_ROOT/src:', job.command)
        self.assertIn("StarVLA headless train patch", job.command)
        self.assertIn("train_cot_motion full train set too small", job.command)
        self.assertIn("val_cot_motion full val set too small", job.command)
        self.assertIn("Qwen2-VL-2B-Instruct", job.command)
        self.assertIn("FORCE_TORCHRUN=1", job.command)
        self.assertIn("NPROC_PER_NODE=16", job.command)
        self.assertIn("FSDRIVE_PHASE=full", job.command)
        self.assertIn("fsdrive_keepalive()", job.command)
        self.assertIn("start_fsdrive_keepalive", job.command)
        self.assertIn("forbidden final checkpoint present", job.command)
        self.assertIn("final_weights", job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("FSDriveCompat", job.command)

    def test_builds_fsdrive_data_phase_without_training(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="fsdrive_data",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_FSDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_FSDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r4",
            worker_gpu="1",
        )

        self.assertEqual(job.algorithm, "fsdrive_data")
        self.assertIn("starvla-upstream-fsdrive-data-nusc-r4", job.display_name)
        self.assertIn("fsdrive_nuscenes_data_upstream_r4", job.run_id)
        self.assertIn("FSDRIVE_PHASE=data", job.command)
        self.assertIn("cached_nuscenes_info.pkl", job.command)
        self.assertIn("MoVQGAN/pretrain_data.py", job.command)
        self.assertIn("create_data/sft_data.py --split train", job.command)
        self.assertIn("create_data/sft_data.py --split val", job.command)
        self.assertIn("fsdrive_keepalive()", job.command)
        self.assertIn("start_fsdrive_keepalive", job.command)
        self.assertIn("data prep finished", job.command)
        self.assertNotIn("llamafactory.cli train", job.command)
        self.assertIn("NPROC_PER_NODE=1", job.command)

    def test_builds_fsdrive_train_phase_requiring_existing_data(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="fsdrive_train",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_FSDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_FSDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r4",
        )

        self.assertEqual(job.algorithm, "fsdrive_train")
        self.assertIn("starvla-upstream-fsdrive-train-nusc-r4", job.display_name)
        self.assertIn("fsdrive_nuscenes_train_upstream_r4", job.run_id)
        self.assertIn("FSDRIVE_PHASE=train", job.command)
        self.assertIn('check_file "$ALG_ROOT/create_data/cached_nuscenes_info.pkl"', job.command)
        self.assertIn('check_file "$ALG_ROOT/MoVQGAN/gt_indices_pretrain.json"', job.command)
        self.assertIn('check_file "$LF_ROOT/data/pretrain_data.json"', job.command)
        self.assertIn('check_file "$LF_ROOT/data/train_cot_motion.json"', job.command)
        self.assertIn('check_file "$LF_ROOT/data/val_cot_motion.json"', job.command)
        self.assertIn("llamafactory.cli train", job.command)
        self.assertNotIn("MoVQGAN/pretrain_data.py", job.command)
        self.assertNotIn("create_data/sft_data.py --split train", job.command)
        self.assertNotIn("data prep finished", job.command)

    def test_builds_fsdrive_eval_command_with_upstream_metric_protocol(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="fsdrive_eval",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_FSDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_FSDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r8",
            fsdrive_train_run_id="fsdrive_nuscenes_train_upstream_r8",
            fsdrive_model_path="/remote/data/outputs/fsdrive_nuscenes_train_upstream_r8/sft",
        )

        self.assertEqual(job.algorithm, "fsdrive_eval")
        self.assertIn("starvla-upstream-fsdrive-eval-nusc-r8", job.display_name)
        self.assertIn("FSDRIVE_PHASE=eval", job.command)
        self.assertIn("FSDRIVE_TRAIN_RUN_ID=fsdrive_nuscenes_train_upstream_r8", job.command)
        self.assertIn("EVAL_MODEL_PATH=/remote/data/outputs/fsdrive_nuscenes_train_upstream_r8/sft", job.command)
        self.assertIn('check_dir "$EVAL_MODEL_PATH"', job.command)
        self.assertIn("scripts/vllm_infer.py", job.command)
        self.assertIn("tools/match.py", job.command)
        self.assertIn("tools/evaluation/evaluation.py --metric uniad", job.command)
        self.assertIn("tools/evaluation/evaluation.py --metric stp3", job.command)
        self.assertNotIn("llamafactory.cli train", job.command)
        self.assertNotIn("MoVQGAN/pretrain_data.py", job.command)

    def test_builds_onedrive_stage1_command_with_public_artifact_gates(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="onedrive_stage1",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ONEDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_ONEDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
        )

        self.assertEqual(job.algorithm, "onedrive_stage1")
        self.assertIn("starvla-upstream-onedrive-stage1-nusc-r1", job.display_name)
        self.assertIn("onedrive_stage1_nuscenes_upstream_r1", job.run_id)
        self.assertTrue(job.command.startswith("set -eu\n"))
        self.assertNotIn("pipefail", job.command)
        self.assertIn("third_party/onedrive", job.command)
        self.assertIn("stage1_perception_pretrain.py", job.command)
        self.assertIn("ONEDRIVE_PHASE=stage1", job.command)
        self.assertIn("data_nusc.zip", job.command)
        self.assertIn("InternVL3-1B", job.command)
        self.assertIn("COLAVLA_ROOT", job.command)
        self.assertIn("projects/mmdet3d_plugin/datasets", job.command)
        self.assertIn('OPENLANE_ROOT="${STARVLA_ONEDRIVE_OPENLANE_ROOT:-$COLAVLA_ROOT/OpenLane-V2}"', job.command)
        self.assertIn('OPENLANE_DEPS="${STARVLA_ONEDRIVE_OPENLANE_DEPS:-$ARTIFACT_ROOT/openlane_python_deps_nodeps}"', job.command)
        self.assertIn("colavla_artifacts/openlane_python_deps_nodeps/ortools", job.command)
        self.assertIn('check_dir "$OPENLANE_ROOT/openlanev2"', job.command)
        self.assertIn('check_dir "$OPENLANE_DEPS/ortools"', job.command)
        self.assertIn('check_dir "$OPENLANE_DEPS/similaritymeasures"', job.command)
        self.assertIn('check_dir "$OPENLANE_DEPS/iso3166"', job.command)
        self.assertIn('ln -sfn "$OPENLANE_ROOT" "$ALG_ROOT/OpenLane-V2"', job.command)
        self.assertIn('export PYTHONPATH="$OPENLANE_DEPS:$OPENLANE_ROOT:', job.command)
        self.assertIn("nuscenes2d_ego_temporal_infos_train.pkl", job.command)
        self.assertIn("lane_obj_train.pkl", job.command)
        self.assertIn("data_dict_subset_B_train.pkl", job.command)
        self.assertNotIn('check_file "$DATA_NUSC_ROOT/data_dict_subset_B_train.pkl"', job.command)
        self.assertIn('if [ -s "$DATA_NUSC_ROOT/$name" ]; then ln -sfn "$DATA_NUSC_ROOT/$name"', job.command)
        self.assertIn("other/kmeans_plan_6.npy", job.command)
        self.assertIn("STARVLA_ONEDRIVE_NUM_GPUS=16", job.command)
        self.assertIn("patched tokenizer save path", job.command)
        self.assertIn("patched Qwen2.5-VL FlashAttention2 import compatibility", job.command)
        self.assertIn("StarVLA Transformers compatibility: symbol is unused here", job.command)
        self.assertIn("patched config", job.command)
        self.assertIn("tools/train.py", job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("OneDriveCompat", job.command)

    def test_builds_onedrive_stage2_and_stage3_checkpoint_chain(self) -> None:
        stage2 = build_upstream_nuscenes_job(
            algorithm="onedrive_stage2",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ONEDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_ONEDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
        )
        stage3 = build_upstream_nuscenes_job(
            algorithm="onedrive_stage3",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ONEDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_ONEDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
        )

        self.assertEqual(stage2.algorithm, "onedrive_stage2")
        self.assertIn("stage2_planning_adaptation.py", stage2.command)
        self.assertIn('check_file "$PREV_STAGE1_CKPT"', stage2.command)
        self.assertIn("PREV_STAGE1_CKPT", stage2.command)
        self.assertIn("tools/train.py", stage2.command)
        self.assertEqual(stage3.algorithm, "onedrive_stage3")
        self.assertIn("stage3_joint_training.py", stage3.command)
        self.assertIn('check_file "$PREV_STAGE2_CKPT"', stage3.command)
        self.assertIn("PREV_STAGE2_CKPT", stage3.command)
        self.assertIn("tools/train.py", stage3.command)

    def test_builds_onedrive_eval_without_training(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="onedrive_eval",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ONEDRIVE_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_ONEDRIVE_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r1",
        )

        self.assertEqual(job.algorithm, "onedrive_eval")
        self.assertIn("starvla-upstream-onedrive-eval-nusc-r1", job.display_name)
        self.assertIn("ONEDRIVE_PHASE=eval", job.command)
        self.assertIn('check_file "$EVAL_CKPT"', job.command)
        self.assertIn("tools/test.py", job.command)
        self.assertIn("evaluation/eval_planning_e2e.py", job.command)
        self.assertNotIn("tools/train.py \"$PATCHED_CFG\"", job.command)

    def test_builds_sparseoccvla_stage1_command_without_final_checkpoint_loads(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="sparseoccvla_stage1",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_SPARSEOCCVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="test",
        )

        self.assertEqual(job.algorithm, "sparseoccvla_stage1")
        self.assertIn("starvla-upstream-sparseoccvla-stage1-nusc-test", job.display_name)
        self.assertTrue(job.command.startswith("set -eu\n"))
        self.assertNotIn("pipefail", job.command)
        self.assertIn("third_party/sparseoccvla", job.command)
        self.assertIn("sparseoccvla_stage1_4d_600q.py", job.command)
        self.assertIn("tools/create_data_nusc.py", job.command)
        self.assertIn("--extra-tag nuscenes2d_ego", job.command)
        self.assertIn("nuscenes2d_ego_temporal_infos_train.pkl", job.command)
        self.assertIn("nuscenes2d_ego_temporal_infos_val.pkl", job.command)
        self.assertIn("check_dir \"$NUSCENES_ROOT/gts\"", job.command)
        self.assertIn("cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim", job.command)
        self.assertIn("forbidden upstream final checkpoint present", job.command)
        self.assertIn("check_absent \"$ARTIFACT_ROOT/ckpts/stage1_4d_600q.pth\"", job.command)
        self.assertIn("check_absent \"$ARTIFACT_ROOT/ckpts/stage3_4d_600q_forecasting.pth\"", job.command)
        self.assertIn("STARVLA_SPARSEOCCVLA_NUM_GPUS=16", job.command)
        self.assertIn('mkdir -p "$WORK_DIR" "$ALG_ROOT/data/nuscenes" "$ALG_ROOT/ckpts" "$ROOT/third_party"', job.command)
        self.assertIn('ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"', job.command)
        self.assertIn('ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/third_party/mmcv"', job.command)
        self.assertIn('INTERNVL_CODE_ROOT="$ALG_ROOT/projects/mmdet3d_plugin/models/internvl_chat"', job.command)
        self.assertIn('check_file "$INTERNVL_CODE_ROOT/internvl/train/constants.py"', job.command)
        self.assertIn('check_file "$INTERNVL_CODE_ROOT/internvl/model/__init__.py"', job.command)
        self.assertIn('ADMLP_ROOT="${STARVLA_SPARSEOCCVLA_ADMLP_ROOT:-$ARTIFACT_ROOT/admlp}"', job.command)
        self.assertIn(
            "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR",
            job.command,
        )
        self.assertIn(
            "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE CASCADE_CKPT DATA_INFO_ROOT ADMLP_ROOT INTERNVL_CODE_ROOT",
            job.command,
        )
        self.assertIn('check_file "$ADMLP_ROOT/stp3_val/data_nuscene.pkl"', job.command)
        self.assertIn('ln -sfn "$ADMLP_ROOT" "$ALG_ROOT/admlp"', job.command)
        self.assertIn("admlp data_nuscene bytes", job.command)
        self.assertIn("scene_name patch", job.command)
        self.assertIn("missing Occ3D gts scene dirs", job.command)
        self.assertIn('export PYTHONPATH="$INTERNVL_CODE_ROOT:', job.command)
        self.assertIn('export _CHECK_PEFT="${_CHECK_PEFT:-0}"', job.command)
        self.assertNotIn("wrote Stage1 internvl import shim", job.command)
        self.assertIn("StarVLA lazy decord import for SparseOccVLA Stage1", job.command)
        self.assertIn("_starvla_sparseoccvla_video_reader", job.command)
        self.assertIn("build_dataset(cfg.data.train)", job.command)
        self.assertIn("build_model(cfg.model", job.command)
        self.assertIn("tools/train.py", job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("SparseOccVLACompat", job.command)

    def test_builds_sparseoccvla_stage3_command_requires_new_stage1_and_text_assets(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="sparseoccvla_stage3",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_SPARSEOCCVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="test",
            worker_gpu="8",
        )

        self.assertEqual(job.algorithm, "sparseoccvla_stage3")
        self.assertIn("starvla-upstream-sparseoccvla-stage3-nusc-test", job.display_name)
        self.assertTrue(job.command.startswith("set -eu\n"))
        self.assertIn("sparseoccvla_stage3_4d_600q_forecasting.py", job.command)
        self.assertIn("STARVLA_SPARSEOCCVLA_STAGE1_CKPT", job.command)
        self.assertIn("sparseoccvla_stage1_nuscenes_upstream_r1/latest.pth", job.command)
        self.assertIn('INTERNVL_ROOT="${STARVLA_SPARSEOCCVLA_INTERNVL_ROOT:-$ARTIFACT_ROOT/ckpts/InternVL2-2B}"', job.command)
        self.assertIn('TEXT_ASSET_ROOT="${STARVLA_SPARSEOCCVLA_TEXT_ASSET_ROOT:-$ARTIFACT_ROOT/data/nuscenes}"', job.command)
        self.assertIn('check_file "$STAGE1_CKPT"', job.command)
        self.assertIn('check_file "$INTERNVL_ROOT/config.json"', job.command)
        self.assertIn('check_json_dir "$TEXT_ASSET_ROOT/desc/train"', job.command)
        self.assertIn('check_json_dir "$TEXT_ASSET_ROOT/conv/train"', job.command)
        self.assertIn('check_json_dir "$TEXT_ASSET_ROOT/keywords/train"', job.command)
        self.assertIn("missing proxy/train or vqa/train text assets", job.command)
        self.assertIn('ADMLP_ROOT="${STARVLA_SPARSEOCCVLA_ADMLP_ROOT:-$ARTIFACT_ROOT/admlp}"', job.command)
        self.assertIn(
            "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR",
            job.command,
        )
        self.assertIn(
            "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE STAGE1_CKPT INTERNVL_ROOT INTERNVL_CODE_ROOT TEXT_ASSET_ROOT DATA_INFO_ROOT ADMLP_ROOT",
            job.command,
        )
        self.assertIn('check_file "$ADMLP_ROOT/stp3_val/data_nuscene.pkl"', job.command)
        self.assertIn('ln -sfn "$ADMLP_ROOT" "$ALG_ROOT/admlp"', job.command)
        self.assertIn("admlp data_nuscene bytes", job.command)
        self.assertIn("scene_name patch", job.command)
        self.assertIn("missing Occ3D gts scene dirs", job.command)
        self.assertIn("patched InternLM2 GenerationMixin compatibility", job.command)
        self.assertIn("llm_path = __import__('os').environ['INTERNVL_ROOT']", job.command)
        self.assertIn("load_from=__import__('os').environ['STAGE1_CKPT']", job.command)
        self.assertIn("cfg.get('load_from', None) != os.environ['STAGE1_CKPT']", job.command)
        self.assertIn("cfg.get('model', {}).get('tokenizer') != os.environ['INTERNVL_ROOT']", job.command)
        self.assertIn("forbidden upstream final checkpoint present", job.command)
        self.assertIn('check_absent "$ARTIFACT_ROOT/ckpts/stage1_4d_600q.pth"', job.command)
        self.assertIn('check_absent "$ARTIFACT_ROOT/ckpts/stage3_4d_600q_forecasting.pth"', job.command)
        self.assertIn('mkdir -p "$WORK_DIR" "$ALG_ROOT/data/nuscenes" "$ALG_ROOT/ckpts" "$ROOT/third_party"', job.command)
        self.assertIn('ln -sfn "$MMLAB_ROOT/mmdetection3d-1.0.0rc6" "$ROOT/third_party/mmdetection3d"', job.command)
        self.assertIn('ln -sfn "$MMLAB_ROOT/mmcv-1.7.2" "$ROOT/third_party/mmcv"', job.command)
        self.assertNotIn("build_model(cfg.model", job.command)
        self.assertIn("tools/train.py", job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("SparseOccVLACompat", job.command)

    def test_builds_sparseoccvla_eval_with_upstream_planning_l2_protocol(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="sparseoccvla_eval",
            workspace_id="workspace-test",
            resource_id="resource-test",
            image="registry.example/starvla:ppu",
            data_source_uri="bmcpfs://example/",
            data_mount="/remote/data/",
            code_root="$STARVLA_DWC_CODE_ROOT",
            env_path="$STARVLA_DWC_ENV",
            mmlab_root="$STARVLA_DWC_MMLAB_ROOT",
            nuscenes_root="$STARVLA_DWC_NUSCENES_ROOT",
            artifact_root="$STARVLA_DWC_SPARSEOCCVLA_ARTIFACT_ROOT",
            output_root="$STARVLA_DWC_OUTPUT_ROOT",
            suffix="r12_iter7032",
            worker_gpu="4",
            sparseoccvla_checkpoint_path="/remote/data/outputs/sparseoccvla/iter_7032.pth",
            sparseoccvla_text_asset_root="/remote/data/downloads/onedrive_artifacts/data_nusc",
        )

        self.assertEqual(job.algorithm, "sparseoccvla_eval")
        self.assertIn("starvla-upstream-sparseoccvla-eval-nusc-r12_iter7032", job.display_name)
        self.assertIn('EVAL_CKPT="${STARVLA_SPARSEOCCVLA_EVAL_CKPT:-/remote/data/outputs/sparseoccvla/iter_7032.pth}"', job.command)
        self.assertIn('TEXT_ASSET_ROOT="${STARVLA_SPARSEOCCVLA_TEXT_ASSET_ROOT:-/remote/data/downloads/onedrive_artifacts/data_nusc}"', job.command)
        self.assertIn(
            "export ROOT ENV MMLAB_ROOT NUSCENES_ROOT ARTIFACT_ROOT OUTPUT_ROOT ALG_ROOT WORK_DIR",
            job.command,
        )
        self.assertIn(
            "export RUN_ID PATCHED_CFG PATCHED_CFG_EVIDENCE STAGE1_CKPT EVAL_CKPT INTERNVL_ROOT INTERNVL_CODE_ROOT TEXT_ASSET_ROOT DATA_INFO_ROOT ADMLP_ROOT",
            job.command,
        )
        self.assertIn('check_file "$EVAL_CKPT"', job.command)
        self.assertIn('check_json_dir "$TEXT_ASSET_ROOT/desc/val"', job.command)
        self.assertIn('check_json_dir "$TEXT_ASSET_ROOT/conv/val"', job.command)
        self.assertIn('ln -sfn "$TEXT_ASSET_ROOT/desc/val" "$ALG_ROOT/data/nuscenes/desc/val"', job.command)
        self.assertIn("patched tools/test.py debug arg compatibility", job.command)
        self.assertIn("patched planning eval Shapely2/matplotlib compatibility", job.command)
        self.assertIn("StarVLA SparseOccVLA matplotlib seaborn style fallback", job.command)
        self.assertIn("seaborn-v0_8-whitegrid", job.command)
        self.assertIn("patched InternLM2 GenerationMixin compatibility", job.command)
        self.assertIn("first_past = None", job.command)
        self.assertIn("past_key_values_length = first_past.shape[2]", job.command)
        self.assertIn("StarVLA InternLM2 attention cache compatibility", job.command)
        self.assertIn("cached_key_value.shape[-2]", job.command)
        self.assertIn("has_past_key_values = False", job.command)
        self.assertIn("not has_past_key_values", job.command)
        self.assertIn("remaining raw inputs_embeds past_key_values gate", job.command)
        self.assertIn("attention_cache_replacements = text.count(old_attention_cache)", job.command)
        self.assertIn("remaining raw past_key_value[0].shape attention cache access", job.command)
        self.assertIn("tools/test.py", job.command)
        self.assertIn('--save_path "$EVAL_SAVE_PATH"', job.command)
        self.assertIn("sparseoccvla_prediction_summary.json", job.command)
        self.assertIn("valid_plan_files", job.command)
        self.assertIn("too few parseable [PT] planning predictions", job.command)
        self.assertIn("evaluation/eval_planning.py", job.command)
        self.assertIn("sparseoccvla_planning_eval.txt", job.command)
        self.assertIn('> "$WORK_DIR/sparseoccvla_planning_eval.txt"', job.command)
        self.assertIn('check_file "$WORK_DIR/sparseoccvla_planning_eval.txt"', job.command)
        self.assertNotIn('| tee "$WORK_DIR/sparseoccvla_planning_eval.txt"', job.command)
        self.assertNotIn("tools/train.py \"$PATCHED_CFG\"", job.command)
        self.assertNotIn("train_starvla.py", job.command)
        self.assertNotIn("SparseOccVLACompat", job.command)

    def test_argv_uses_high_priority_worker_resources(self) -> None:
        job = build_upstream_nuscenes_job(
            algorithm="colavla",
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
            suffix="test",
        )

        argv = job.argv("/path/to/dlc")

        self.assertIn("--priority", argv)
        self.assertEqual(argv[argv.index("--priority") + 1], "9")
        self.assertIn("--workers", argv)
        self.assertEqual(argv[argv.index("--workers") + 1], "1")
        self.assertIn("--oversold_type", argv)
        self.assertEqual(argv[argv.index("--oversold_type") + 1], "ForbiddenQuotaOverSold")
        self.assertIn("--aimaster_args", argv)
        self.assertIn("--enable-job-hang-detection=True", argv[argv.index("--aimaster_args") + 1])
        self.assertIn("--worker_gpu", argv)
        self.assertIn("16", argv)
        self.assertIn("--worker_cpu", argv)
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
                    "--env-path",
                    "$STARVLA_DWC_COLAVLA_ENV",
                    "--mmlab-root",
                    "$STARVLA_DWC_MMLAB_ROOT",
                    "--nuscenes-root",
                    "$STARVLA_DWC_NUSCENES_ROOT",
                    "--artifact-root",
                    "$STARVLA_DWC_COLAVLA_ARTIFACT_ROOT",
                    "--output-root",
                    "$STARVLA_DWC_OUTPUT_ROOT",
                    "--suffix",
                    "test",
                ]
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(len(payload["jobs"]), 1)
        self.assertEqual(payload["jobs"][0]["algorithm"], "colavla")
        self.assertEqual(payload["jobs"][0]["priority"], 9)

    def test_materializes_long_command_script_and_submits_short_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            script_path = Path(tmp_dir) / "job.sh"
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
                    "--env-path",
                    "$STARVLA_DWC_COLAVLA_ENV",
                    "--mmlab-root",
                    "$STARVLA_DWC_MMLAB_ROOT",
                    "--nuscenes-root",
                    "$STARVLA_DWC_NUSCENES_ROOT",
                    "--artifact-root",
                    "$STARVLA_DWC_COLAVLA_ARTIFACT_ROOT",
                    "--output-root",
                    "$STARVLA_DWC_OUTPUT_ROOT",
                    "--suffix",
                    "test",
                    "--remote-command-script",
                    "/remote/data/workdir/scripts/colavla_test.sh",
                    "--local-command-script-output",
                    str(script_path),
                ]
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

            self.assertEqual(exit_code, 0)
            self.assertEqual(payload["jobs"][0]["command"], "bash /remote/data/workdir/scripts/colavla_test.sh")
            self.assertEqual(payload["command_script"]["local_output"], str(script_path))
            self.assertEqual(payload["command_script"]["remote_path"], "/remote/data/workdir/scripts/colavla_test.sh")
            self.assertTrue(script_path.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash\nset -eu\n"))

    def test_materialize_command_script_quotes_remote_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            job = build_upstream_nuscenes_job(
                algorithm="colavla",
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
                suffix="test",
            )

            wrapped = materialize_command_script(
                job,
                local_output=Path(tmp_dir) / "job.sh",
                remote_path="/remote/data/workdir/scripts/with space.sh",
            )

        self.assertEqual(wrapped.command, "bash '/remote/data/workdir/scripts/with space.sh'")
        self.assertNotEqual(job.command, wrapped.command)


if __name__ == "__main__":
    unittest.main()
