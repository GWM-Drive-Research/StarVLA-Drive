"""Apply small, reviewable runtime patches to the upstream OneVL checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_upstream_patch_v1"

INFER_FLOAT_HEAD_ARG = '''    parser.add_argument("--float_head_only", action="store_true",
                        help="When using --float_head_type, write float_pred "
                             "results and skip autoregressive text generation")
'''

INFER_FLOAT_HEAD_ARG_ANCHOR = '''    parser.add_argument("--float_head_output_dim", type=int, default=24,
                        help="Float head output dim (default 24 = 8 waypoints * 3)")
'''

INFER_FLOAT_HEAD_ONLY_BLOCK = '''            if args.float_head_only:
                output_dict["latency"] = output_dict.get(
                    "float_head_latency", output_dict.get("forward_latency", 0.0))
                output_dict["messages"] = messages
                output_dict["GT"] = item.get("GT", "")
                output_dict["output_text"] = json.dumps(
                    output_dict.get("float_pred", []))
                if idx < 3 or idx % 100 == 0:
                    print(f"\\n=== Sample {idx} ===")
                    print(f"  FloatPred: {output_dict.get('float_pred')}")
                output_list.append(output_dict)
                os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
                with open(args.output_path, 'w') as f:
                    json.dump(output_list, f, indent=4, ensure_ascii=False)
                continue

'''

INFER_FLOAT_HEAD_ONLY_ANCHOR = '''            del fwd_out, hidden_states
            torch.cuda.empty_cache()

        # ---- Generate answer ----
'''

RUN_INFER_FLOAT_HEAD_CONFIG = '''FLOAT_HEAD_TYPE=${FLOAT_HEAD_TYPE:-""}
FLOAT_HEAD_OUTPUT_DIM=${FLOAT_HEAD_OUTPUT_DIM:-24}
FLOAT_HEAD_ONLY=${FLOAT_HEAD_ONLY:-false}
'''

RUN_INFER_FLOAT_HEAD_CONFIG_ANCHOR = '''PREFIX_K=${PREFIX_K:-0}

# ---- Aux text decoder (set DECODER_EXPLAIN=true to enable) ----
'''

RUN_INFER_FLOAT_HEAD_FLAGS = '''if [ -n "${FLOAT_HEAD_TYPE}" ] && [ "${FLOAT_HEAD_TYPE}" != "none" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --float_head_type ${FLOAT_HEAD_TYPE} --float_head_output_dim ${FLOAT_HEAD_OUTPUT_DIM}"
fi
if [ "${FLOAT_HEAD_ONLY}" = "true" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --float_head_only"
fi
'''

RUN_INFER_FLOAT_HEAD_FLAGS_ANCHOR = '''EXTRA_FLAGS=""
if [ "${DECODER_EXPLAIN}" = "true" ]; then
'''

GALORE_BNB_IMPORT_ANCHOR = """if is_bitsandbytes_available():
    from .adamw8bit import GaLoreAdamW8bit
"""

GALORE_BNB_IMPORT_PATCH = """try:
    _STARVLA_BITSANDBYTES_AVAILABLE = is_bitsandbytes_available()
except BaseException:
    _STARVLA_BITSANDBYTES_AVAILABLE = False

if _STARVLA_BITSANDBYTES_AVAILABLE:
    try:
        from .adamw8bit import GaLoreAdamW8bit
    except BaseException:
        _STARVLA_BITSANDBYTES_AVAILABLE = False
"""

LORA_LAYERS_BNB_GUARD_ANCHOR = "dispatchers = []\n"

LORA_LAYERS_BNB_GUARD_PATCH = """dispatchers = []

_STARVLA_ORIGINAL_IS_BNB_AVAILABLE = is_bnb_available
_STARVLA_ORIGINAL_IS_BNB_4BIT_AVAILABLE = is_bnb_4bit_available


def _starvla_safe_bnb_available(check):
    try:
        available = bool(check())
    except BaseException:
        return False
    if not available:
        return False
    try:
        import bitsandbytes  # noqa: F401
    except BaseException:
        return False
    return True


_STARVLA_BNB_AVAILABLE = _starvla_safe_bnb_available(_STARVLA_ORIGINAL_IS_BNB_AVAILABLE)


def is_bnb_available():
    return _STARVLA_BNB_AVAILABLE


def is_bnb_4bit_available():
    if not _STARVLA_BNB_AVAILABLE:
        return False
    return _starvla_safe_bnb_available(_STARVLA_ORIGINAL_IS_BNB_4BIT_AVAILABLE)
"""

TUNERS_MAPPING_LORA_IMPORT_ANCHOR = "from .lora import LoRA, LoRAConfig\n"

TUNERS_MAPPING_LORA_IMPORT_PATCH = """import os

if os.environ.get('STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT', '0') == '1':
    LoRA = None
    LoRAConfig = None
else:
    from .lora import LoRA, LoRAConfig
"""

TUNERS_MAPPING_LORA_ENTRY_ANCHOR = "    SwiftTuners.LORA: (LoRAConfig, LoRA),\n"

TUNERS_MAPPING_END_ANCHOR = """    SwiftTuners.REFT: (ReftConfig, Reft),
}
"""

TUNERS_MAPPING_END_PATCH = """    SwiftTuners.REFT: (ReftConfig, Reft),
}
if LoRAConfig is not None and LoRA is not None:
    SWIFT_MAPPING[SwiftTuners.LORA] = (LoRAConfig, LoRA)
"""


def patch_onevl_infer(repo_root: str | Path = ".") -> dict[str, Any]:
    """Patch ``third_party/onevl/infer_onevl.py`` for metric-only MLP inference."""

    root = Path(repo_root)
    target = root / "third_party" / "onevl" / "infer_onevl.py"
    run_infer = root / "third_party" / "onevl" / "run_infer.sh"
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "target": str(target),
        "run_infer": str(run_infer),
        "status": "missing",
        "changed": False,
        "patches": [],
        "claim_boundary": (
            "This is a runtime compatibility overlay for released upstream OneVL "
            "inference. It does not change model weights or metric logic."
        ),
    }
    if not target.exists():
        payload["error"] = "infer_onevl.py not found"
        return payload

    text = target.read_text(encoding="utf-8")
    changed = False
    patches: list[str] = []

    if "--float_head_only" not in text:
        if INFER_FLOAT_HEAD_ARG_ANCHOR not in text:
            payload["status"] = "failed"
            payload["error"] = "float_head_output_dim parser anchor not found"
            return payload
        text = text.replace(INFER_FLOAT_HEAD_ARG_ANCHOR, INFER_FLOAT_HEAD_ARG_ANCHOR + INFER_FLOAT_HEAD_ARG, 1)
        changed = True
        patches.append("add_float_head_only_arg")

    if "if args.float_head_only:" not in text:
        if INFER_FLOAT_HEAD_ONLY_ANCHOR not in text:
            payload["status"] = "failed"
            payload["error"] = "generate-answer anchor not found"
            return payload
        text = text.replace(
            INFER_FLOAT_HEAD_ONLY_ANCHOR,
            INFER_FLOAT_HEAD_ONLY_ANCHOR.replace(
                "        # ---- Generate answer ----\n",
                INFER_FLOAT_HEAD_ONLY_BLOCK + "        # ---- Generate answer ----\n",
            ),
            1,
        )
        changed = True
        patches.append("skip_generate_after_float_head")

    if changed:
        target.write_text(text, encoding="utf-8")

    if run_infer.exists():
        run_text = run_infer.read_text(encoding="utf-8")
        run_changed = False
        if "FLOAT_HEAD_ONLY" not in run_text:
            if RUN_INFER_FLOAT_HEAD_CONFIG_ANCHOR not in run_text:
                payload["status"] = "failed"
                payload["error"] = "run_infer float-head config anchor not found"
                return payload
            run_text = run_text.replace(
                RUN_INFER_FLOAT_HEAD_CONFIG_ANCHOR,
                "PREFIX_K=${PREFIX_K:-0}\n\n# ---- Float head (MLP waypoint metric path) ----\n"
                + RUN_INFER_FLOAT_HEAD_CONFIG
                + "\n# ---- Aux text decoder (set DECODER_EXPLAIN=true to enable) ----\n",
                1,
            )
            run_changed = True
            patches.append("add_run_infer_float_head_config")
        if "--float_head_only" not in run_text:
            if RUN_INFER_FLOAT_HEAD_FLAGS_ANCHOR not in run_text:
                payload["status"] = "failed"
                payload["error"] = "run_infer extra-flags anchor not found"
                return payload
            run_text = run_text.replace(
                RUN_INFER_FLOAT_HEAD_FLAGS_ANCHOR,
                "EXTRA_FLAGS=\"\"\n"
                + RUN_INFER_FLOAT_HEAD_FLAGS
                + "if [ \"${DECODER_EXPLAIN}\" = \"true\" ]; then\n",
                1,
            )
            run_changed = True
            patches.append("add_run_infer_float_head_flags")
        if run_changed:
            run_infer.write_text(run_text, encoding="utf-8")
            changed = True

    payload.update({"status": "patched" if changed else "already_patched", "changed": changed, "patches": patches})
    return payload


def patch_onevl_training(repo_root: str | Path = ".") -> dict[str, Any]:
    """Patch optional bitsandbytes imports that can crash on DLC PPU images."""

    root = Path(repo_root)
    target = root / "third_party" / "onevl_training" / "swift" / "optimizers" / "galore" / "__init__.py"
    lora_target = root / "third_party" / "onevl_training" / "swift" / "tuners" / "lora_layers.py"
    mapping_target = root / "third_party" / "onevl_training" / "swift" / "tuners" / "mapping.py"
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "target": str(target),
        "targets": {
            "galore": str(target),
            "lora_layers": str(lora_target),
            "tuners_mapping": str(mapping_target),
        },
        "status": "missing",
        "changed": False,
        "patches": [],
        "claim_boundary": (
            "This is a runtime compatibility overlay for released upstream OneVL training. "
            "It only guards optional bitsandbytes optimizer registration on DLC PPU images."
        ),
    }
    if not target.exists() and not lora_target.exists() and not mapping_target.exists():
        payload["error"] = "onevl_training bitsandbytes import targets not found"
        return payload

    changed = False
    patches: list[str] = []

    if target.exists():
        text = target.read_text(encoding="utf-8")
        if "_STARVLA_BITSANDBYTES_AVAILABLE" not in text:
            if GALORE_BNB_IMPORT_ANCHOR not in text:
                payload["status"] = "failed"
                payload["error"] = "galore bitsandbytes import anchor not found"
                return payload
            target.write_text(text.replace(GALORE_BNB_IMPORT_ANCHOR, GALORE_BNB_IMPORT_PATCH, 1), encoding="utf-8")
            changed = True
            patches.append("guard_galore_bitsandbytes_import")

    if lora_target.exists():
        lora_text = lora_target.read_text(encoding="utf-8")
        if "_STARVLA_ORIGINAL_IS_BNB_AVAILABLE" not in lora_text:
            if LORA_LAYERS_BNB_GUARD_ANCHOR not in lora_text:
                payload["status"] = "failed"
                payload["error"] = "lora_layers bitsandbytes guard anchor not found"
                return payload
            lora_target.write_text(
                lora_text.replace(LORA_LAYERS_BNB_GUARD_ANCHOR, LORA_LAYERS_BNB_GUARD_PATCH, 1),
                encoding="utf-8",
            )
            changed = True
            patches.append("guard_lora_layers_bitsandbytes_detection")

    if mapping_target.exists():
        mapping_text = mapping_target.read_text(encoding="utf-8")
        if "STARVLA_ONEVL_DISABLE_BNB_LORA_IMPORT" not in mapping_text:
            if TUNERS_MAPPING_LORA_IMPORT_ANCHOR not in mapping_text:
                payload["status"] = "failed"
                payload["error"] = "tuners mapping lora import anchor not found"
                return payload
            if TUNERS_MAPPING_LORA_ENTRY_ANCHOR not in mapping_text:
                payload["status"] = "failed"
                payload["error"] = "tuners mapping lora entry anchor not found"
                return payload
            if TUNERS_MAPPING_END_ANCHOR not in mapping_text:
                payload["status"] = "failed"
                payload["error"] = "tuners mapping end anchor not found"
                return payload
            mapping_text = mapping_text.replace(TUNERS_MAPPING_LORA_IMPORT_ANCHOR, TUNERS_MAPPING_LORA_IMPORT_PATCH, 1)
            mapping_text = mapping_text.replace(TUNERS_MAPPING_LORA_ENTRY_ANCHOR, "", 1)
            mapping_text = mapping_text.replace(TUNERS_MAPPING_END_ANCHOR, TUNERS_MAPPING_END_PATCH, 1)
            mapping_target.write_text(mapping_text, encoding="utf-8")
            changed = True
            patches.append("guard_tuners_mapping_lora_import")

    payload.update({"status": "patched" if changed else "already_patched", "changed": changed, "patches": patches})
    return payload


def patch_onevl_upstream(repo_root: str | Path = ".") -> dict[str, Any]:
    """Apply all StarVLA OneVL upstream runtime overlays that match this checkout."""

    components = {
        "infer": patch_onevl_infer(repo_root),
        "training": patch_onevl_training(repo_root),
    }
    failed = {name: item for name, item in components.items() if item.get("status") == "failed"}
    found = {name: item for name, item in components.items() if item.get("status") != "missing"}
    changed = any(item.get("changed") for item in components.values())
    if failed:
        status = "failed"
    elif changed:
        status = "patched"
    elif found:
        status = "already_patched"
    else:
        status = "missing"
    return {
        "format": FORMAT_VERSION,
        "status": status,
        "changed": changed,
        "components": components,
        "claim_boundary": (
            "These are runtime compatibility overlays for released upstream OneVL code. "
            "They do not change model weights, metric logic, or the training recipe."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch upstream OneVL inference for StarVLA metric runs.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    payload = patch_onevl_upstream(args.repo_root)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if payload.get("status") in {"patched", "already_patched"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
