import tempfile
import unittest
from pathlib import Path

from starVLA.tools.patch_onevl_upstream import patch_onevl_infer, patch_onevl_training, patch_onevl_upstream


MINIMAL_INFER = '''import json

def main():
    parser.add_argument("--float_head_output_dim", type=int, default=24,
                        help="Float head output dim (default 24 = 8 waypoints * 3)")
            del fwd_out, hidden_states
            torch.cuda.empty_cache()

        # ---- Generate answer ----
'''

MINIMAL_RUN_INFER = '''PREFIX_K=${PREFIX_K:-0}

# ---- Aux text decoder (set DECODER_EXPLAIN=true to enable) ----
DECODER_EXPLAIN=${DECODER_EXPLAIN:-false}

# ---- Build extra CLI flags ----
EXTRA_FLAGS=""
if [ "${DECODER_EXPLAIN}" = "true" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --decoder_explain"
fi
'''

MINIMAL_GALORE_INIT = '''from transformers.utils import is_bitsandbytes_available

from .adafactor import GaLoreAdafactor
from .adamw import GaLoreAdamW
from .utils import GaLoreConfig, GaloreOptimizerCallback

if is_bitsandbytes_available():
    from .adamw8bit import GaLoreAdamW8bit
'''

MINIMAL_LORA_LAYERS = '''from peft.import_utils import is_bnb_4bit_available, is_bnb_available

dispatchers = []

if is_bnb_available():
    import bitsandbytes as bnb

if is_bnb_4bit_available():
    pass
'''

MINIMAL_TUNERS_MAPPING = '''from .adapter import Adapter, AdapterConfig
from .lora import LoRA, LoRAConfig
from .reft import Reft, ReftConfig

class SwiftTuners:
    ADAPTER = 'ADAPTER'
    LORA = 'LORA'
    REFT = 'reft'

SWIFT_MAPPING = {
    SwiftTuners.ADAPTER: (AdapterConfig, Adapter),
    SwiftTuners.LORA: (LoRAConfig, LoRA),
    SwiftTuners.REFT: (ReftConfig, Reft),
}
'''


class PatchOneVLUpstreamTest(unittest.TestCase):
    def test_patch_adds_float_head_only_mode_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            infer = root / "third_party" / "onevl" / "infer_onevl.py"
            infer.parent.mkdir(parents=True)
            infer.write_text(MINIMAL_INFER, encoding="utf-8")
            run_infer = root / "third_party" / "onevl" / "run_infer.sh"
            run_infer.write_text(MINIMAL_RUN_INFER, encoding="utf-8")

            first = patch_onevl_infer(root)
            second = patch_onevl_infer(root)
            text = infer.read_text(encoding="utf-8")
            run_text = run_infer.read_text(encoding="utf-8")

        self.assertEqual(first["status"], "patched")
        self.assertEqual(second["status"], "already_patched")
        self.assertIn("--float_head_only", text)
        self.assertIn("if args.float_head_only:", text)
        self.assertEqual(text.count("--float_head_only"), 1)
        self.assertIn("FLOAT_HEAD_TYPE", run_text)
        self.assertIn("--float_head_only", run_text)

    def test_patch_guards_optional_bitsandbytes_optimizer_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "third_party" / "onevl_training" / "swift" / "optimizers" / "galore" / "__init__.py"
            target.parent.mkdir(parents=True)
            target.write_text(MINIMAL_GALORE_INIT, encoding="utf-8")

            first = patch_onevl_training(root)
            second = patch_onevl_training(root)
            text = target.read_text(encoding="utf-8")

        self.assertEqual(first["status"], "patched")
        self.assertEqual(second["status"], "already_patched")
        self.assertIn("_STARVLA_BITSANDBYTES_AVAILABLE", text)
        self.assertIn("except BaseException", text)
        self.assertEqual(text.count("GaLoreAdamW8bit"), 1)

    def test_patch_guards_lora_layers_bitsandbytes_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "third_party" / "onevl_training" / "swift" / "tuners" / "lora_layers.py"
            target.parent.mkdir(parents=True)
            target.write_text(MINIMAL_LORA_LAYERS, encoding="utf-8")

            first = patch_onevl_training(root)
            second = patch_onevl_training(root)
            text = target.read_text(encoding="utf-8")

        self.assertEqual(first["status"], "patched")
        self.assertEqual(second["status"], "already_patched")
        self.assertIn("_STARVLA_ORIGINAL_IS_BNB_AVAILABLE", text)
        self.assertIn("_starvla_safe_bnb_available", text)
        self.assertIn("import bitsandbytes", text)

    def test_patch_guards_tuners_mapping_lora_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            target = root / "third_party" / "onevl_training" / "swift" / "tuners" / "mapping.py"
            target.parent.mkdir(parents=True)
            target.write_text(MINIMAL_TUNERS_MAPPING, encoding="utf-8")

            first = patch_onevl_training(root)
            second = patch_onevl_training(root)
            text = target.read_text(encoding="utf-8")

        self.assertEqual(first["status"], "patched")
        self.assertEqual(second["status"], "already_patched")
        self.assertIn("STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT", text)
        self.assertIn("LoRAConfig is not None", text)
        self.assertNotIn("    SwiftTuners.LORA: (LoRAConfig, LoRA),", text)

    def test_patch_combines_matching_upstream_components(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            infer = root / "third_party" / "onevl" / "infer_onevl.py"
            infer.parent.mkdir(parents=True)
            infer.write_text(MINIMAL_INFER, encoding="utf-8")
            run_infer = root / "third_party" / "onevl" / "run_infer.sh"
            run_infer.write_text(MINIMAL_RUN_INFER, encoding="utf-8")
            galore = root / "third_party" / "onevl_training" / "swift" / "optimizers" / "galore" / "__init__.py"
            galore.parent.mkdir(parents=True)
            galore.write_text(MINIMAL_GALORE_INIT, encoding="utf-8")
            lora_layers = root / "third_party" / "onevl_training" / "swift" / "tuners" / "lora_layers.py"
            lora_layers.parent.mkdir(parents=True)
            lora_layers.write_text(MINIMAL_LORA_LAYERS, encoding="utf-8")
            mapping = root / "third_party" / "onevl_training" / "swift" / "tuners" / "mapping.py"
            mapping.write_text(MINIMAL_TUNERS_MAPPING, encoding="utf-8")

            payload = patch_onevl_upstream(root)

        self.assertEqual(payload["status"], "patched")
        self.assertTrue(payload["changed"])
        self.assertEqual(payload["components"]["infer"]["status"], "patched")
        self.assertEqual(payload["components"]["training"]["status"], "patched")


if __name__ == "__main__":
    unittest.main()
