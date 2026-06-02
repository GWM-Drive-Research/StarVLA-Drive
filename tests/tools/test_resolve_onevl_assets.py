import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from starVLA.tools.resolve_onevl_assets import (
    FORMAT_VERSION,
    main,
    resolve_onevl_assets,
    write_onevl_asset_resolution,
)


class ResolveOneVLAssetsTest(unittest.TestCase):
    def test_missing_env_maps_required_public_assets_to_downloadable_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            payload = resolve_onevl_assets(repo_root=root, env={}, output_root=root / "outputs")

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["status"], "missing")
        assets = {asset["name"]: asset for asset in payload["assets"]}
        self.assertEqual(set(assets), {"released_navsim_mlp_checkpoint", "qwen3_vl_base", "visual_aux_decoder"})
        self.assertEqual(assets["released_navsim_mlp_checkpoint"]["model_id"], "xiaomi-research/OneVL_mlp_NAVSIM")
        self.assertEqual(assets["released_navsim_mlp_checkpoint"]["status"], "will_download")
        self.assertIn("STARVLA_ONEVL_MODEL_PATH", payload["env_exports"])
        self.assertNotIn("STARVLA_ONEVL_AR_MODEL_PATH", payload["env_exports"])

    def test_existing_env_path_takes_precedence_over_default_asset_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model = root / "weights" / "onevl"
            model.mkdir(parents=True)
            payload = resolve_onevl_assets(
                repo_root=root,
                env={"STARVLA_ONEVL_MODEL_PATH": str(model)},
                output_root=root / "outputs",
            )

        asset = next(item for item in payload["assets"] if item["env"] == "STARVLA_ONEVL_MODEL_PATH")
        self.assertEqual(asset["status"], "present_env")
        self.assertEqual(asset["local_path"], str(model))
        self.assertEqual(payload["env_exports"]["STARVLA_ONEVL_MODEL_PATH"], str(model))

    def test_download_uses_huggingface_snapshot_and_writes_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)

            def fake_download(asset, local_path):
                local_path.mkdir(parents=True)
                (local_path / "config.json").write_text("{}", encoding="utf-8")
                return str(local_path)

            with patch("starVLA.tools.resolve_onevl_assets._snapshot_download", side_effect=fake_download):
                payload = resolve_onevl_assets(
                    repo_root=root,
                    env={},
                    output_root=root / "outputs",
                    download=True,
                    asset_names=["visual_aux_decoder"],
                )
                written = write_onevl_asset_resolution(
                    payload,
                    output_json=root / "assets.json",
                    export_env=root / "assets.env",
                )

            env_text = Path(written["export_env"]).read_text(encoding="utf-8")
            json_payload = json.loads(Path(written["output_json"]).read_text(encoding="utf-8"))

        self.assertEqual(payload["status"], "ready")
        self.assertEqual(json_payload["assets"][0]["status"], "downloaded")
        self.assertIn("export STARVLA_ONEVL_VISUAL_AUX_DECODER=", env_text)

    def test_check_remote_records_hf_metadata_without_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            fake_info = SimpleNamespace(
                private=False,
                sha="abc123",
                siblings=[
                    SimpleNamespace(rfilename="config.json", size=100),
                    SimpleNamespace(rfilename="model.safetensors.index.json", size=200),
                    SimpleNamespace(rfilename="tokenizer.json", size=300),
                    SimpleNamespace(rfilename="model-00001-of-00002.safetensors", size=400),
                ],
            )

            with patch("starVLA.tools.resolve_onevl_assets._model_info_with_timeout", return_value=fake_info) as model_info:
                payload = resolve_onevl_assets(
                    repo_root=root,
                    env={},
                    output_root=root / "outputs",
                    check_remote=True,
                    remote_timeout_sec=7,
                    asset_names=["released_navsim_mlp_checkpoint"],
                )

        asset = payload["assets"][0]
        self.assertEqual(asset["status"], "will_download")
        self.assertEqual(asset["remote"]["status"], "reachable")
        self.assertEqual(asset["remote"]["sha"], "abc123")
        self.assertEqual(asset["remote"]["file_count"], 4)
        self.assertEqual(asset["remote"]["total_size_bytes"], 1000)
        self.assertEqual(asset["remote"]["missing_required_files"], [])
        model_info.assert_called_once_with("xiaomi-research/OneVL_mlp_NAVSIM", 7.0)

    def test_check_remote_surfaces_missing_required_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            fake_info = SimpleNamespace(
                private=False,
                sha="abc123",
                siblings=[SimpleNamespace(rfilename="config.json", size=100)],
            )

            with patch("starVLA.tools.resolve_onevl_assets._model_info_with_timeout", return_value=fake_info):
                payload = resolve_onevl_assets(
                    repo_root=root,
                    env={},
                    output_root=root / "outputs",
                    check_remote=True,
                    asset_names=["visual_aux_decoder"],
                )

        remote = payload["assets"][0]["remote"]
        self.assertEqual(remote["status"], "missing_required_files")
        self.assertIn("model.safetensors.index.json", remote["missing_required_files"])
        self.assertIn("tokenization_qwen3vl_visual.py", remote["missing_required_files"])

    def test_cli_writes_resolution_artifacts_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "assets.json"
            export_env = root / "assets.env"
            exit_code = main(
                [
                    "--repo-root",
                    str(root),
                    "--output-root",
                    str(root / "outputs"),
                    "--output-json",
                    str(output_json),
                    "--export-env",
                    str(export_env),
                ]
            )
            json_exists = output_json.exists()
            env_exists = export_env.exists()

        self.assertEqual(exit_code, 0)
        self.assertTrue(json_exists)
        self.assertTrue(env_exists)

    def test_cli_accepts_check_remote_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            output_json = root / "assets.json"
            fake_info = SimpleNamespace(
                private=False,
                sha="abc123",
                siblings=[
                    SimpleNamespace(rfilename="config.json", size=100),
                    SimpleNamespace(rfilename="model.safetensors.index.json", size=200),
                    SimpleNamespace(rfilename="tokenizer.json", size=300),
                ],
            )

            with patch("starVLA.tools.resolve_onevl_assets._model_info_with_timeout", return_value=fake_info):
                exit_code = main(
                    [
                        "--repo-root",
                        str(root),
                        "--output-root",
                        str(root / "outputs"),
                        "--asset",
                        "released_navsim_mlp_checkpoint",
                        "--check-remote",
                        "--remote-timeout-sec",
                        "7",
                        "--output-json",
                        str(output_json),
                    ]
                )
            payload = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["assets"][0]["remote"]["status"], "reachable")


if __name__ == "__main__":
    unittest.main()
