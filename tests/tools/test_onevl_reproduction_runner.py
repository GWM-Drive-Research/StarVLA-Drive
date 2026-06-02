import json
import tempfile
import unittest
from pathlib import Path

from starVLA.tools.onevl_reproduction_runner import (
    FORMAT_VERSION,
    build_onevl_reproduction_plan,
    main,
    write_onevl_reproduction_plan,
)


def touch(path: Path, content: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class OneVLReproductionRunnerTest(unittest.TestCase):
    def test_missing_env_reports_exact_blockers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            plan = build_onevl_reproduction_plan(repo_root=tmp_dir, env={})

        self.assertEqual(plan["format"], FORMAT_VERSION)
        self.assertFalse(plan["ready"]["inference"])
        self.assertFalse(plan["ready"]["training"])
        self.assertFalse(plan["ready"]["official_metric"])
        missing_env = {item["env"] for item in plan["requirements"] if item["status"] == "missing"}
        downloadable_env = {item["env"] for item in plan["requirements"] if item["status"] == "will_download"}
        self.assertIn("STARVLA_ONEVL_MODEL_PATH", downloadable_env)
        self.assertIn("STARVLA_ONEVL_QWEN3VL_4B", downloadable_env)
        self.assertIn("STARVLA_ONEVL_VISUAL_AUX_DECODER", downloadable_env)
        model_rows = [item for item in plan["requirements"] if item["env"] == "STARVLA_ONEVL_MODEL_PATH"]
        self.assertEqual(model_rows[0]["model_id"], "xiaomi-research/OneVL_mlp_NAVSIM")
        self.assertIn("STARVLA_ONEVL_NAVSIM_SCORE_CSV", missing_env)
        manifest_rows = [item for item in plan["requirements"] if item["env"] == "STARVLA_ONEVL_MANIFEST"]
        self.assertEqual(manifest_rows[0]["status"], "path_missing")

    def test_complete_inputs_generate_upstream_first_command_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "models" / "onevl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            image_root = root / "navsim" / "images"
            for path in (model, qwen, visual, image_root):
                path.mkdir(parents=True)
            manifest = touch(root / "navsim" / "manifest.jsonl", "")
            env = {
                "STARVLA_ONEVL_MODEL_PATH": str(model),
                "STARVLA_ONEVL_IMAGE_BASE_PATH": str(image_root),
                "STARVLA_ONEVL_NAVSIM_REF_JSON": str(touch(root / "navsim" / "ref.json", '{"predictions": []}')),
                "STARVLA_ONEVL_NAVSIM_SCORE_CSV": str(touch(root / "navsim" / "score.csv", "token,valid,score\n")),
                "STARVLA_ONEVL_NAVSIM_SCORE_TXT": str(touch(root / "navsim" / "score.txt", "run\n0.0\n0_1\n")),
                "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual),
                "STARVLA_ONEVL_TRAIN_JSONL": str(touch(root / "navsim" / "train.jsonl", "{}\n")),
            }

            plan = build_onevl_reproduction_plan(
                repo_root=root,
                env=env,
                output_root=root / "outputs",
                manifest_path=manifest,
            )
            written = write_onevl_reproduction_plan(plan, root / "plan")
            script = Path(written["script_path"]).read_text(encoding="utf-8")
            json_exists = Path(written["json_path"]).exists()

        self.assertTrue(plan["ready"]["inference"])
        self.assertTrue(plan["ready"]["training"])
        self.assertTrue(plan["ready"]["official_metric"])
        self.assertEqual(plan["claim_boundary"], "ready_to_run_not_evidence")
        command_text = "\n".join(step["command"] for step in plan["steps"])
        step_names = [step["name"] for step in plan["steps"]]
        self.assertIn("starVLA.tools.resolve_onevl_assets", command_text)
        self.assertIn("--check-remote", command_text)
        self.assertIn("check_onevl_inference_inputs", step_names)
        self.assertIn("starVLA.tools.onevl_upstream_inference preflight", command_text)
        self.assertIn("onevl_inference_preflight.json", command_text)
        self.assertIn("starVLA.tools.onevl_upstream_inference export-set", command_text)
        self.assertIn("starVLA.tools.audit_onevl_checkpoint", command_text)
        self.assertIn("third_party/onevl/infer_onevl.py", command_text)
        self.assertIn("--prefix_k 0", command_text)
        self.assertIn("--float_head_only", command_text)
        self.assertNotIn("--visual_decoder_explain", command_text)
        self.assertIn("onevl_navsim_exported_test.json", command_text)
        self.assertNotIn("--test_set_path " + str(root / "navsim" / "test.json"), command_text)
        self.assertIn("starVLA.tools.collect_onevl_navsim_metric", command_text)
        self.assertIn("--artifact-origin starvla_official_run", command_text)
        self.assertIn("starVLA.tools.onevl_training_recipe --preflight-only", command_text)
        self.assertIn("onevl_training_preflight.json", command_text)
        self.assertIn("starVLA.tools.onevl_training_recipe", command_text)
        self.assertIn("set -euo pipefail", script)
        self.assertNotIn("'${STARVLA_ONEVL_MODEL_PATH:?missing}'", script)
        self.assertTrue(json_exists)

    def test_visual_decoder_explain_can_be_enabled_for_qualitative_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "models" / "onevl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            image_root = root / "navsim" / "images"
            for path in (model, qwen, visual, image_root):
                path.mkdir(parents=True)
            manifest = touch(root / "navsim" / "manifest.jsonl", "")
            env = {
                "STARVLA_ONEVL_MODEL_PATH": str(model),
                "STARVLA_ONEVL_IMAGE_BASE_PATH": str(image_root),
                "STARVLA_ONEVL_NAVSIM_REF_JSON": str(touch(root / "navsim" / "ref.json", '{"predictions": []}')),
                "STARVLA_ONEVL_NAVSIM_SCORE_CSV": str(touch(root / "navsim" / "score.csv", "token,valid,score\n")),
                "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual),
                "STARVLA_ONEVL_TRAIN_JSONL": str(touch(root / "navsim" / "train.jsonl", "{}\n")),
                "STARVLA_ONEVL_VISUAL_DECODER_EXPLAIN": "true",
            }

            plan = build_onevl_reproduction_plan(
                repo_root=root,
                env=env,
                output_root=root / "outputs",
                manifest_path=manifest,
            )
            command_text = "\n".join(step["command"] for step in plan["steps"])

        self.assertIn("--visual_decoder_explain", command_text)
        self.assertIn("--float_head_only", command_text)
        self.assertIn("--c_thought_visual 4", command_text)
        self.assertIn("--max_visual_tokens 2560", command_text)
        self.assertIn("--visual_aux_visual_condition", command_text)

    def test_can_use_upstream_run_infer_for_multi_gpu_sharding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "models" / "onevl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            image_root = root / "navsim" / "images"
            for path in (model, qwen, visual, image_root):
                path.mkdir(parents=True)
            manifest = touch(root / "navsim" / "manifest.jsonl", "")
            env = {
                "STARVLA_ONEVL_MODEL_PATH": str(model),
                "STARVLA_ONEVL_IMAGE_BASE_PATH": str(image_root),
                "STARVLA_ONEVL_NAVSIM_REF_JSON": str(touch(root / "navsim" / "ref.json", '{"predictions": []}')),
                "STARVLA_ONEVL_NAVSIM_SCORE_CSV": str(touch(root / "navsim" / "score.csv", "token,valid,score\n")),
                "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual),
                "STARVLA_ONEVL_TRAIN_JSONL": str(touch(root / "navsim" / "train.jsonl", "{}\n")),
                "STARVLA_ONEVL_USE_RUN_INFER": "true",
            }

            plan = build_onevl_reproduction_plan(
                repo_root=root,
                env=env,
                output_root=root / "outputs",
                manifest_path=manifest,
            )
            command_text = "\n".join(step["command"] for step in plan["steps"])

        self.assertIn("third_party/onevl/run_infer.sh", command_text)
        self.assertIn("FLOAT_HEAD_TYPE=mlp", command_text)
        self.assertIn("FLOAT_HEAD_ONLY=true", command_text)
        self.assertIn("OUTPUT_PATH=", command_text)

    def test_eval_command_can_generate_score_csv_inside_reproduction_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "models" / "onevl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            image_root = root / "navsim" / "images"
            for path in (model, qwen, visual, image_root):
                path.mkdir(parents=True)
            score_csv = root / "outputs" / "score.csv"
            manifest = touch(root / "navsim" / "manifest.jsonl", "")
            env = {
                "STARVLA_ONEVL_MODEL_PATH": str(model),
                "STARVLA_ONEVL_IMAGE_BASE_PATH": str(image_root),
                "STARVLA_ONEVL_NAVSIM_REF_JSON": str(touch(root / "navsim" / "ref.json", '{"predictions": []}')),
                "STARVLA_ONEVL_NAVSIM_SCORE_CSV": str(score_csv),
                "STARVLA_ONEVL_NAVSIM_EVAL_COMMAND": "python official_eval.py --input {navsim_eval_input} --csv {score_csv}",
                "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual),
                "STARVLA_ONEVL_TRAIN_JSONL": str(touch(root / "navsim" / "train.jsonl", "{}\n")),
            }

            plan = build_onevl_reproduction_plan(
                repo_root=root,
                env=env,
                output_root=root / "outputs",
                manifest_path=manifest,
            )
            script = "\n".join(step["command"] for step in plan["steps"])
            step_names = [step["name"] for step in plan["steps"]]

        self.assertTrue(plan["ready"]["official_metric"])
        self.assertIn("will_generate", {item["status"] for item in plan["requirements"]})
        self.assertIn("run_navsim_official_eval", step_names)
        self.assertLess(step_names.index("convert_navsim_eval"), step_names.index("run_navsim_official_eval"))
        self.assertLess(step_names.index("run_navsim_official_eval"), step_names.index("collect_official_metric"))
        self.assertIn("--input", script)
        self.assertIn(str(score_csv), script)

    def test_navsim_image_root_can_be_generated_from_dwc_openscene_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "models" / "onevl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            source = root / "navsim_source"
            for path in (
                model,
                qwen,
                visual,
                source / "test_sensor_blobs" / "test",
                source / "trainval_sensor_blobs" / "trainval",
            ):
                path.mkdir(parents=True)
            manifest = touch(root / "navsim" / "manifest.jsonl", "")
            env = {
                "STARVLA_ONEVL_MODEL_PATH": str(model),
                "STARVLA_ONEVL_NAVSIM_REF_JSON": str(touch(root / "navsim" / "ref.json", '{"predictions": []}')),
                "STARVLA_ONEVL_NAVSIM_SCORE_CSV": str(touch(root / "navsim" / "score.csv", "token,valid,score\n")),
                "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual),
                "STARVLA_ONEVL_TRAIN_JSONL": str(touch(root / "navsim" / "train.jsonl", "{}\n")),
                "DWC_OPENSCENE_ROOT": str(source),
            }

            plan = build_onevl_reproduction_plan(
                repo_root=root,
                env=env,
                output_root=root / "outputs",
                manifest_path=manifest,
            )
            command_text = "\n".join(step["command"] for step in plan["steps"])
            step_names = [step["name"] for step in plan["steps"]]
            image_rows = [item for item in plan["requirements"] if item["env"] == "STARVLA_ONEVL_IMAGE_BASE_PATH"]

        self.assertTrue(plan["ready"]["inference"])
        self.assertEqual(image_rows[0]["status"], "will_generate")
        self.assertEqual(image_rows[0]["source"], "onevl_navsim_image_root_shim")
        self.assertIn("prepare_onevl_navsim_image_root", step_names)
        self.assertLess(step_names.index("prepare_onevl_navsim_image_root"), step_names.index("check_onevl_inference_inputs"))
        self.assertIn("starVLA.tools.prepare_onevl_navsim_image_root", command_text)

    def test_default_navsim_submission_eval_is_generated_when_devkit_and_metric_cache_are_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "models" / "onevl"
            qwen = root / "models" / "qwen"
            visual = root / "models" / "visual"
            image_root = root / "navsim" / "images"
            devkit = root / "navsim_devkit"
            metric_cache = root / "metric_cache"
            for path in (model, qwen, visual, image_root, metric_cache):
                path.mkdir(parents=True)
            touch(devkit / "navsim" / "planning" / "script" / "run_pdm_score_from_submission.py", "")
            token_map = touch(root / "third_party" / "onevl" / "output" / "navsim" / "navsim_results_eval.csv", "token,cur_id\nabc,navsim_4s_test_00000001\n")
            ref = touch(root / "third_party" / "onevl" / "output" / "navsim" / "navsim_results_eval.json", '{"predictions": []}')
            manifest = touch(root / "navsim" / "manifest.jsonl", "")
            env = {
                "STARVLA_ONEVL_MODEL_PATH": str(model),
                "STARVLA_ONEVL_IMAGE_BASE_PATH": str(image_root),
                "STARVLA_ONEVL_QWEN3VL_4B": str(qwen),
                "STARVLA_ONEVL_VISUAL_AUX_DECODER": str(visual),
                "STARVLA_ONEVL_TRAIN_JSONL": str(touch(root / "navsim" / "train.jsonl", "{}\n")),
                "NAVSIM_DEVKIT_ROOT": str(devkit),
                "NAVSIM_METRIC_CACHE": str(metric_cache),
                "NAVSIM_EVAL_PYTHON": str(root / "navsim_eval_env" / "bin" / "python"),
            }

            plan = build_onevl_reproduction_plan(
                repo_root=root,
                env=env,
                output_root=root / "outputs",
                manifest_path=manifest,
            )
            command_text = "\n".join(step["command"] for step in plan["steps"])
            step_names = [step["name"] for step in plan["steps"]]
            ref_rows = [item for item in plan["requirements"] if item["env"] == "STARVLA_ONEVL_NAVSIM_REF_JSON"]
            score_rows = [item for item in plan["requirements"] if item["env"] == "STARVLA_ONEVL_NAVSIM_SCORE_CSV"]

        self.assertEqual(ref_rows[0]["status"], "present")
        self.assertEqual(ref_rows[0]["value"], str(ref))
        self.assertEqual(score_rows[0]["status"], "will_generate")
        self.assertIn("check_navsim_official_eval", step_names)
        self.assertIn("build_navsim_submission", step_names)
        self.assertLess(step_names.index("convert_navsim_eval"), step_names.index("check_navsim_official_eval"))
        self.assertLess(step_names.index("check_navsim_official_eval"), step_names.index("build_navsim_submission"))
        self.assertIn("starVLA.tools.onevl_navsim_submission", command_text)
        self.assertIn("--preflight", command_text)
        self.assertIn("onevl_navsim_preflight.json", command_text)
        self.assertIn(str(token_map), command_text)
        self.assertIn("run_pdm_score_from_submission.py", command_text)
        self.assertIn("onevl_navsim_score.csv", command_text)
        build_command = next(step["command"] for step in plan["steps"] if step["name"] == "build_navsim_submission")
        self.assertIn("--navsim-devkit-root", build_command)
        self.assertIn(str(devkit), build_command)
        self.assertTrue(build_command.startswith(str(root / "navsim_eval_env" / "bin" / "python")))

    def test_cli_writes_plan_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output = root / "plan"
            exit_code = main(["--repo-root", str(root), "--output-dir", str(output)])
            payload = json.loads((output / "onevl_reproduction_plan.json").read_text(encoding="utf-8"))
            script_exists = (output / "run_onevl_reproduction.sh").exists()

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertTrue(script_exists)


if __name__ == "__main__":
    unittest.main()
