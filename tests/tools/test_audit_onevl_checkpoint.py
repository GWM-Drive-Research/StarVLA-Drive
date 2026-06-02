import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from starVLA.tools.audit_onevl_checkpoint import (
    FORMAT_VERSION,
    audit_onevl_checkpoint,
    main,
)


class AuditOneVLCheckpointTest(unittest.TestCase):
    def test_audits_required_onevl_weight_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")
            (ckpt / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            save_file(
                {
                    "model.language_model.embed_tokens.weight": torch.zeros(2, 2),
                    "_latent_cot_float_head.net.0.weight": torch.zeros(2, 2),
                    "_latent_cot_aux_decoder.model.embed_tokens.weight": torch.zeros(2, 2),
                    "_latent_cot_latent_proj.0.weight": torch.zeros(2, 2),
                    "_latent_cot_visual_aux_decoder.model.embed_tokens.weight": torch.zeros(2, 2),
                    "_latent_cot_visual_latent_proj.0.weight": torch.zeros(2, 2),
                },
                ckpt / "model.safetensors",
            )

            payload = audit_onevl_checkpoint(
                ckpt,
                require_float_head=True,
                require_language_aux=True,
                require_visual_aux=True,
            )

        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["status"], "passed")
        self.assertTrue(payload["checks"]["base_model"]["present"])
        self.assertTrue(payload["checks"]["float_head"]["present"])
        self.assertTrue(payload["checks"]["language_aux_decoder"]["present"])
        self.assertTrue(payload["checks"]["visual_aux_decoder"]["present"])
        self.assertEqual(payload["safetensors_files"], 1)

    def test_reports_missing_required_prefixes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "ckpt"
            ckpt.mkdir()
            save_file({"model.language_model.embed_tokens.weight": torch.zeros(2, 2)}, ckpt / "model.safetensors")

            payload = audit_onevl_checkpoint(ckpt, require_float_head=True)

        self.assertEqual(payload["status"], "failed")
        self.assertIn("missing required prefix group: float_head", payload["issues"])

    def test_cli_writes_audit_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ckpt = root / "ckpt"
            output = root / "audit.json"
            ckpt.mkdir()
            save_file(
                {
                    "model.language_model.embed_tokens.weight": torch.zeros(2, 2),
                    "_latent_cot_float_head.net.0.weight": torch.zeros(2, 2),
                },
                ckpt / "model.safetensors",
            )

            exit_code = main([str(ckpt), "--require-float-head", "--output", str(output)])
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "passed")


if __name__ == "__main__":
    unittest.main()
