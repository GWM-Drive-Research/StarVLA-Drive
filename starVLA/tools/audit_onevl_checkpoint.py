"""Audit released OneVL checkpoint files before inference or training parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_checkpoint_audit_v1"

PREFIX_GROUPS = {
    "base_model": ("model.", "lm_head."),
    "float_head": ("_latent_cot_float_head.",),
    "language_aux_decoder": ("_latent_cot_aux_decoder.",),
    "language_latent_projection": ("_latent_cot_latent_proj.",),
    "visual_aux_decoder": ("_latent_cot_visual_aux_decoder.",),
    "visual_latent_projection": ("_latent_cot_visual_latent_proj.",),
}


def audit_onevl_checkpoint(
    checkpoint_dir: str | Path,
    *,
    require_float_head: bool = False,
    require_language_aux: bool = False,
    require_visual_aux: bool = False,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect OneVL checkpoint key prefixes without instantiating Qwen3-VL."""

    root = Path(checkpoint_dir)
    issues: list[str] = []
    if not root.exists():
        raise FileNotFoundError(f"OneVL checkpoint does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"OneVL checkpoint must be a directory: {root}")

    keys = _checkpoint_keys(root)
    if not keys:
        issues.append("checkpoint has no safetensors keys")

    checks = {name: _prefix_check(keys, prefixes) for name, prefixes in PREFIX_GROUPS.items()}
    required = ["base_model"]
    if require_float_head:
        required.append("float_head")
    if require_language_aux:
        required.extend(["language_aux_decoder", "language_latent_projection"])
    if require_visual_aux:
        required.extend(["visual_aux_decoder", "visual_latent_projection"])
    for name in required:
        if not checks[name]["present"]:
            issues.append(f"missing required prefix group: {name}")

    config_files = {
        "config_json": root / "config.json",
        "generation_config_json": root / "generation_config.json",
        "preprocessor_config_json": root / "preprocessor_config.json",
        "tokenizer_json": root / "tokenizer.json",
        "tokenizer_config_json": root / "tokenizer_config.json",
    }
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "checkpoint_dir": str(root),
        "status": "passed" if not issues else "failed",
        "issues": issues,
        "key_count": len(keys),
        "safetensors_files": len(sorted(root.glob("*.safetensors"))),
        "has_index_json": (root / "model.safetensors.index.json").exists(),
        "config_files": {name: path.exists() for name, path in config_files.items()},
        "checks": checks,
        "claim_boundary": (
            "This audit validates OneVL checkpoint structure only. It is not an "
            "official metric or faithful reproduction claim."
        ),
    }
    if output_path is not None:
        _write_json(Path(output_path), payload)
    return payload


def _checkpoint_keys(root: Path) -> tuple[str, ...]:
    index = root / "model.safetensors.index.json"
    if index.exists():
        payload = json.loads(index.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map", {})
        if isinstance(weight_map, dict):
            return tuple(sorted(str(key) for key in weight_map))
    keys: set[str] = set()
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError("safetensors is required to audit OneVL checkpoints") from exc
    for path in sorted(root.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys.update(str(key) for key in handle.keys())
    return tuple(sorted(keys))


def _prefix_check(keys: tuple[str, ...], prefixes: tuple[str, ...]) -> dict[str, Any]:
    matches = [key for key in keys if key.startswith(prefixes)]
    return {
        "present": bool(matches),
        "prefixes": list(prefixes),
        "matched_keys": len(matches),
        "examples": matches[:5],
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a OneVL checkpoint directory.")
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--require-float-head", action="store_true")
    parser.add_argument("--require-language-aux", action="store_true")
    parser.add_argument("--require-visual-aux", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    payload = audit_onevl_checkpoint(
        args.checkpoint_dir,
        require_float_head=args.require_float_head,
        require_language_aux=args.require_language_aux,
        require_visual_aux=args.require_visual_aux,
        output_path=args.output,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
