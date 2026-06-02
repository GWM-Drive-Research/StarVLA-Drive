import json
import os
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.onevl_training_recipe import (
    build_onevl_training_recipe,
    check_onevl_training_inputs,
    write_onevl_training_recipe,
)


class OneVLTrainingRecipeTest(unittest.TestCase):
    def test_builds_three_stage_recipe_aligned_with_upstream_scripts(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
        )

        self.assertEqual([stage.name for stage in recipe.stages], ["stage0_sft", "stage1_aux_init", "stage2_e2e"])
        stage0, stage1, stage2 = recipe.stages
        self.assertEqual(stage0.script, "run_script/train/navsim/sft_distributed_stage0_vis4_txt2_bs64.sh")
        self.assertEqual(stage1.script, "run_script/train/navsim/sft_distributed_stage1_vis4_txt2_bs64.sh")
        self.assertEqual(stage2.script, "run_script/train/navsim/sft_distributed_stage2_vis4_txt2_bs64.sh")
        self.assertEqual(stage1.env["LATENT_COT_C_THOUGHT_VISUAL"], "4")
        self.assertEqual(stage1.env["LATENT_COT_C_THOUGHT"], "2")
        self.assertEqual(stage1.env["LATENT_COT_FREEZE_MAIN_MODEL"], "true")
        self.assertEqual(stage2.env["LATENT_COT_FREEZE_MAIN_MODEL"], "false")
        self.assertEqual(stage2.env["LATENT_COT_VISUAL_AUX_MODEL_PATH"], "/models/visual_aux")
        self.assertEqual(stage0.log_path, "/outputs/onevl/logs/stage0_sft.log")
        self.assertEqual(stage1.log_path, "/outputs/onevl/logs/stage1_aux_init.log")
        self.assertEqual(stage2.log_path, "/outputs/onevl/logs/stage2_e2e.log")
        self.assertIn("--model_type qwen3_vl_latent_cot", stage1.command)
        self.assertIn("--num_train_epochs 5", stage2.command)

    def test_builds_max_steps_training_smoke_override(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
            max_steps=1,
        )

        for stage in recipe.stages:
            self.assertIn("--max_steps 1", stage.command)

    def test_builds_save_steps_training_smoke_override(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
            max_steps=1,
            save_steps=1,
        )

        stage0, stage1, stage2 = recipe.stages
        self.assertIn("--save_steps 1", stage0.command)
        self.assertIn("--save_steps 1", stage2.command)
        self.assertNotIn("--save_steps 1", stage1.command)
        for stage in recipe.stages:
            self.assertIn("--max_steps 1", stage.command)

    def test_builds_training_recipe_with_root_image_dir(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
            image_root="/data/navsim_images",
        )

        for stage in recipe.stages:
            self.assertEqual(stage.env["ROOT_IMAGE_DIR"], "/data/navsim_images")

    def test_builds_training_recipe_with_smoke_memory_overrides(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
            per_device_train_batch_size=1,
            deepspeed="zero2_offload",
        )

        for stage in recipe.stages:
            self.assertIn("--per_device_train_batch_size 1", stage.command)
            self.assertIn("--deepspeed zero2_offload", stage.command)

    def test_stage_checkpoint_overrides_feed_later_stages_only(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
            stage0_model_path="/outputs/stage0/checkpoint-1",
            stage1_model_path="/outputs/stage1/checkpoint-1",
        )

        stage0, stage1, stage2 = recipe.stages
        self.assertIn('--model "/models/qwen3vl"', stage0.command)
        self.assertIn('--model "/outputs/stage0/checkpoint-1"', stage1.command)
        self.assertIn('--model "/outputs/stage1/checkpoint-1"', stage2.command)

    def test_stage2_resume_checkpoint_is_stage2_only(self) -> None:
        recipe = build_onevl_training_recipe(
            qwen_model_path="/models/qwen3vl",
            visual_aux_model_path="/models/visual_aux",
            dataset_path="/data/navsim_vis4_text2.jsonl",
            output_root="/outputs/onevl",
            stage1_model_path="/outputs/stage1/checkpoint-50",
            stage2_resume_from_checkpoint="/outputs/stage2/checkpoint-200",
        )

        stage0, stage1, stage2 = recipe.stages
        self.assertNotIn("--resume_from_checkpoint", stage0.command)
        self.assertNotIn("--resume_from_checkpoint", stage1.command)
        self.assertIn('--model "/outputs/stage1/checkpoint-50"', stage2.command)
        self.assertIn('--resume_from_checkpoint "/outputs/stage2/checkpoint-200"', stage2.command)

    def test_writes_recipe_and_executable_stage_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "recipe"
            recipe = build_onevl_training_recipe(
                qwen_model_path="/models/qwen3vl",
                visual_aux_model_path="/models/visual_aux",
                dataset_path="/data/navsim.jsonl",
                output_root="/outputs/onevl",
                pythonpath_prefix="/repo/third_party/onevl_training",
            )

            written = write_onevl_training_recipe(recipe, output_dir)
            payload = json.loads(written.recipe_json.read_text(encoding="utf-8"))
            stage1_script = (output_dir / "stage1_aux_init.sh").read_text(encoding="utf-8")

        self.assertEqual(payload["format"], "starvla_onevl_training_recipe_v1")
        self.assertEqual(len(payload["stages"]), 3)
        self.assertEqual(payload["stages"][1]["log_path"], "/outputs/onevl/logs/stage1_aux_init.log")
        self.assertIn("export PYTHONPATH=/repo/third_party/onevl_training:${PYTHONPATH:-}", stage1_script)
        self.assertIn("NPROC_PER_NODE", stage1_script)
        self.assertIn("CUDA_VISIBLE_DEVICES", stage1_script)
        self.assertIn('export NNODES="${WORKER_NUM:-${NNODES:-1}}"', stage1_script)
        self.assertIn("export PYTHONUNBUFFERED=1", stage1_script)
        self.assertIn("export TF_CPP_MIN_LOG_LEVEL=3", stage1_script)
        self.assertIn("LATENT_COT_VISUAL_AUX_MODEL_PATH", stage1_script)
        self.assertIn('LOG_PATH="/outputs/onevl/logs/stage1_aux_init.log"', stage1_script)
        self.assertIn('mkdir -p "$(dirname "${LOG_PATH}")"', stage1_script)
        self.assertIn('"swift" sft', stage1_script)
        self.assertIn('} 2>&1 | tee "${LOG_PATH}"', stage1_script)
        self.assertTrue(written.recipe_json.name.endswith(".json"))
        self.assertEqual(len(written.stage_scripts), 3)

    def test_training_preflight_passes_for_valid_upstream_layout_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            training_root = root / "third_party" / "onevl_training"
            self._write_required_training_files(training_root)
            dataset = root / "data" / "train.jsonl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            swift = root / "bin" / "swift"
            qwen.mkdir(parents=True)
            visual.mkdir(parents=True)
            swift.parent.mkdir(parents=True)
            swift.write_text("#!/usr/bin/env bash\necho swift-help\n", encoding="utf-8")
            os.chmod(swift, 0o755)
            dataset.parent.mkdir(parents=True)
            dataset.write_text(json.dumps(self._valid_training_row()) + "\n", encoding="utf-8")

            payload = check_onevl_training_inputs(
                repo_root=root,
                training_root=training_root,
                qwen_model_path=qwen,
                visual_aux_model_path=visual,
                dataset_path=dataset,
                swift_bin=str(swift),
            )

        self.assertEqual(payload["status"], "passed")
        self.assertEqual(payload["dataset"]["valid_rows"], 1)
        self.assertEqual(payload["dataset"]["rows_scanned"], 1)
        self.assertEqual(payload["swift_command"]["ok"], True)
        self.assertEqual(payload["issues"], [])

    def test_training_preflight_blocks_missing_assets_and_invalid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            training_root = root / "third_party" / "onevl_training"
            self._write_required_training_files(training_root)
            dataset = root / "data" / "train.jsonl"
            dataset.parent.mkdir(parents=True)
            dataset.write_text(json.dumps({"messages": [], "images": []}) + "\n", encoding="utf-8")

            payload = check_onevl_training_inputs(
                repo_root=root,
                training_root=training_root,
                qwen_model_path=root / "missing_qwen",
                visual_aux_model_path=root / "missing_visual",
                dataset_path=dataset,
                swift_bin=str(root / "missing_swift"),
            )

        self.assertEqual(payload["status"], "blocked")
        issue_text = "\n".join(payload["issues"])
        self.assertIn("missing qwen_model_path", issue_text)
        self.assertIn("missing visual_aux_model_path", issue_text)
        self.assertIn("invalid dataset rows", issue_text)
        self.assertIn("swift command unavailable", issue_text)

    @staticmethod
    def _valid_training_row() -> dict:
        return {
            "messages": [
                {"role": "user", "content": "<image> is the front view."},
                {
                    "role": "assistant",
                    "content": (
                        "<|start-latent-vis|><|latent-vis|><|latent-vis|><|latent-vis|><|latent-vis|>"
                        "<|end-latent-vis|><|start-latent|><|latent|><|latent|><|end-latent|>"
                        "<answer>[1.00, 0.00, 0.00], [2.00, 0.00, 0.00], [3.00, 0.00, 0.00], "
                        "[4.00, 0.00, 0.00], [5.00, 0.00, 0.00], [6.00, 0.00, 0.00], "
                        "[7.00, 0.00, 0.00], [8.00, 0.00, 0.00]</answer>"
                    ),
                },
            ],
            "images": ["navsim/example.jpg"],
            "think_steps": "keep lane",
            "future_image_tokens": "<|image start|><|visual token 000001|>",
        }

    @staticmethod
    def _write_required_training_files(training_root: Path) -> None:
        for rel in (
            "swift/model/models/latent_cot.py",
            "swift/template/templates/qwen.py",
            "swift/loss/latent_cot.py",
            "run_script/train/navsim/sft_distributed_stage0_vis4_txt2_bs64.sh",
            "run_script/train/navsim/sft_distributed_stage1_vis4_txt2_bs64.sh",
            "run_script/train/navsim/sft_distributed_stage2_vis4_txt2_bs64.sh",
        ):
            path = training_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# required by test\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
