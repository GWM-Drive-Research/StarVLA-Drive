"""Resolve public OneVL checkpoint assets into local, mountable paths."""

from __future__ import annotations

import argparse
import json
import os
import signal
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_asset_resolution_v1"
DEFAULT_OUTPUT_ROOT = "outputs/starvla_drive"
DEFAULT_ASSET_SUBDIR = "onevl_public_assets"


@dataclass(frozen=True)
class PublicOneVLAsset:
    name: str
    env: str
    model_id: str
    local_dir_name: str
    surface: str
    purpose: str
    required_for_default_plan: bool = True
    allow_patterns: tuple[str, ...] = ()
    required_remote_files: tuple[str, ...] = ("config.json", "model.safetensors.index.json", "tokenizer.json")


PUBLIC_ONEVL_ASSETS: tuple[PublicOneVLAsset, ...] = (
    PublicOneVLAsset(
        name="released_navsim_mlp_checkpoint",
        env="STARVLA_ONEVL_MODEL_PATH",
        model_id="xiaomi-research/OneVL_mlp_NAVSIM",
        local_dir_name="xiaomi-research__OneVL_mlp_NAVSIM",
        surface="inference",
        purpose="Preferred released NAVSIM checkpoint for upstream infer_navsim_mlp.sh parity.",
    ),
    PublicOneVLAsset(
        name="qwen3_vl_base",
        env="STARVLA_ONEVL_QWEN3VL_4B",
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        local_dir_name="Qwen__Qwen3-VL-4B-Instruct",
        surface="training",
        purpose="Base VLM for OneVL stage-0 SFT and auxiliary decoder architecture.",
    ),
    PublicOneVLAsset(
        name="visual_aux_decoder",
        env="STARVLA_ONEVL_VISUAL_AUX_DECODER",
        model_id="xiaomi-research/OneVL_visual_decoder_pt",
        local_dir_name="xiaomi-research__OneVL_visual_decoder_pt",
        surface="training",
        purpose="Released visual auxiliary decoder initialization for stage-1/2 training.",
        required_remote_files=(
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenization_qwen3vl_visual.py",
            "processing_qwen3vl_visual.py",
        ),
    ),
    PublicOneVLAsset(
        name="released_navsim_ar_checkpoint",
        env="STARVLA_ONEVL_AR_MODEL_PATH",
        model_id="xiaomi-research/OneVL_NAVSIM",
        local_dir_name="xiaomi-research__OneVL_NAVSIM",
        surface="inference_optional",
        purpose="Alternative NAVSIM autoregressive checkpoint without the MLP waypoint head.",
        required_for_default_plan=False,
    ),
)


def default_asset_root(repo_root: str | Path = ".", output_root: str | Path = DEFAULT_OUTPUT_ROOT) -> Path:
    """Return the default public-asset directory inside StarVLA outputs."""

    root = Path(repo_root)
    output = Path(output_root)
    if not output.is_absolute():
        output = root / output
    return output / DEFAULT_ASSET_SUBDIR


def resolve_onevl_assets(
    *,
    repo_root: str | Path = ".",
    env: Mapping[str, str] | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    asset_root: str | Path | None = None,
    download: bool = False,
    check_remote: bool = False,
    remote_timeout_sec: float = 30.0,
    asset_names: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Resolve public OneVL assets from env overrides or default HF cache targets.

    The function does not download by default. With ``download=True`` it uses
    ``huggingface_hub.snapshot_download`` and writes files into deterministic
    StarVLA-managed directories that can be mounted into DWC/DLC jobs.
    """

    root = Path(repo_root)
    environment = dict(os.environ if env is None else env)
    resolved_root = _resolve_asset_root(
        repo_root=root,
        output_root=output_root,
        asset_root=asset_root,
        env=environment,
    )
    selected = _select_assets(asset_names)
    entries = [
        _resolve_one_asset(
            asset,
            root=root,
            asset_root=resolved_root,
            env=environment,
            download=download,
            check_remote=check_remote,
            remote_timeout_sec=remote_timeout_sec,
        )
        for asset in selected
    ]
    required_entries = [entry for entry in entries if entry["required_for_default_plan"]]
    return {
        "format": FORMAT_VERSION,
        "asset_root": str(resolved_root),
        "download_requested": download,
        "remote_check_requested": check_remote,
        "remote_timeout_sec": remote_timeout_sec,
        "status": "ready" if all(entry["exists"] for entry in required_entries) else "missing",
        "assets": entries,
        "env_exports": {
            str(entry["env"]): str(entry["local_path"])
            for entry in required_entries
            if entry["exists"] or entry["status"] in {"will_download", "downloaded"}
        },
        "claim_boundary": (
            "This resolver only materializes public checkpoint assets. It is not "
            "inference, training, or official metric evidence."
        ),
    }


def write_onevl_asset_resolution(
    payload: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    export_env: str | Path | None = None,
) -> dict[str, str]:
    """Write resolver JSON and optional shell exports."""

    written: dict[str, str] = {}
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written["output_json"] = str(path)
    if export_env is not None:
        path = Path(export_env)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Generated by starVLA.tools.resolve_onevl_assets.",
            "# Source this file before running OneVL reproduction commands.",
        ]
        exports = payload.get("env_exports", {})
        if isinstance(exports, Mapping):
            for key in sorted(exports):
                lines.append(f"export {key}={shlex.quote(str(exports[key]))}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["export_env"] = str(path)
    return written


def asset_entry_by_env(payload: Mapping[str, Any], env_name: str) -> Mapping[str, Any] | None:
    """Return the resolved asset entry that exports ``env_name``."""

    assets = payload.get("assets", ())
    if not isinstance(assets, Sequence) or isinstance(assets, (str, bytes)):
        return None
    for entry in assets:
        if isinstance(entry, Mapping) and entry.get("env") == env_name:
            return entry
    return None


def _resolve_asset_root(
    *,
    repo_root: Path,
    output_root: str | Path,
    asset_root: str | Path | None,
    env: Mapping[str, str],
) -> Path:
    raw = asset_root or env.get("STARVLA_ONEVL_ASSET_ROOT", "")
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else repo_root / path
    return default_asset_root(repo_root=repo_root, output_root=output_root)


def _select_assets(asset_names: Iterable[str] | None) -> tuple[PublicOneVLAsset, ...]:
    if asset_names is None:
        return tuple(asset for asset in PUBLIC_ONEVL_ASSETS if asset.required_for_default_plan)
    names = tuple(asset_names)
    available = {asset.name: asset for asset in PUBLIC_ONEVL_ASSETS}
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(f"unknown OneVL public asset(s): {', '.join(unknown)}")
    return tuple(available[name] for name in names)


def _resolve_one_asset(
    asset: PublicOneVLAsset,
    *,
    root: Path,
    asset_root: Path,
    env: Mapping[str, str],
    download: bool,
    check_remote: bool,
    remote_timeout_sec: float,
) -> dict[str, Any]:
    env_value = env.get(asset.env, "")
    local_path = _path_from_env_or_default(env_value, root=root, default=asset_root / asset.local_dir_name)
    exists_before = local_path.exists()
    status = _status_for_asset(env_value=env_value, exists=exists_before)
    error = ""
    if download and not exists_before:
        try:
            _snapshot_download(asset, local_path)
            status = "downloaded"
        except Exception as exc:  # pragma: no cover - network and auth failures are environment-specific.
            status = "download_failed"
            error = str(exc)
    exists_after = local_path.exists()
    if status == "will_download" and exists_after:
        status = "present_default"
    payload = {
        "name": asset.name,
        "env": asset.env,
        "model_id": asset.model_id,
        "surface": asset.surface,
        "purpose": asset.purpose,
        "required_for_default_plan": asset.required_for_default_plan,
        "local_path": str(local_path),
        "source": "env" if env_value else "public_hf_default",
        "status": status,
        "exists": exists_after,
        "download_command": (
            "python3 -m starVLA.tools.resolve_onevl_assets "
            f"--asset-root {shlex.quote(str(asset_root))} "
            f"--asset {shlex.quote(asset.name)} --download"
        ),
        "error": error,
    }
    if check_remote:
        payload["remote"] = _check_remote_asset(asset, timeout_sec=remote_timeout_sec)
    return payload


def _path_from_env_or_default(env_value: str, *, root: Path, default: Path) -> Path:
    if not env_value:
        return default
    path = Path(env_value)
    return path if path.is_absolute() else root / path


def _status_for_asset(*, env_value: str, exists: bool) -> str:
    if env_value and exists:
        return "present_env"
    if env_value:
        return "path_missing_env"
    if exists:
        return "present_default"
    return "will_download"


def _snapshot_download(asset: PublicOneVLAsset, local_path: Path) -> str:
    from huggingface_hub import snapshot_download

    local_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "repo_id": asset.model_id,
        "local_dir": str(local_path),
        "local_dir_use_symlinks": False,
    }
    if asset.allow_patterns:
        kwargs["allow_patterns"] = list(asset.allow_patterns)
    return str(snapshot_download(**kwargs))


def _check_remote_asset(asset: PublicOneVLAsset, *, timeout_sec: float) -> dict[str, Any]:
    """Return lightweight Hugging Face metadata without downloading weights."""

    try:
        info = _model_info_with_timeout(asset.model_id, timeout_sec)
    except Exception as exc:  # pragma: no cover - network and auth failures are environment-specific.
        return {
            "checked": True,
            "status": "unreachable",
            "model_id": asset.model_id,
            "error": str(exc),
            "required_files": list(asset.required_remote_files),
            "missing_required_files": list(asset.required_remote_files),
        }

    siblings = list(getattr(info, "siblings", ()) or ())
    files = []
    total_size = 0
    paths = set()
    for sibling in siblings:
        path = str(getattr(sibling, "rfilename", ""))
        if not path:
            continue
        size = getattr(sibling, "size", None)
        if isinstance(size, int):
            total_size += size
        paths.add(path)
        files.append({"path": path, "size_bytes": size if isinstance(size, int) else None})
    missing_required = [path for path in asset.required_remote_files if path not in paths]
    return {
        "checked": True,
        "status": "reachable" if not missing_required else "missing_required_files",
        "model_id": asset.model_id,
        "private": bool(getattr(info, "private", False)),
        "sha": str(getattr(info, "sha", "")),
        "file_count": len(files),
        "total_size_bytes": total_size,
        "total_size_gb": round(total_size / 1_000_000_000, 3),
        "required_files": list(asset.required_remote_files),
        "missing_required_files": missing_required,
        "sample_files": files[:12],
    }


def _model_info(model_id: str) -> Any:
    from huggingface_hub import HfApi

    return HfApi().model_info(model_id, files_metadata=True)


class _RemoteCheckTimeout(TimeoutError):
    pass


def _model_info_with_timeout(model_id: str, timeout_sec: float) -> Any:
    """Call ``model_info`` with a process-local alarm when supported."""

    if timeout_sec <= 0:
        return _model_info(model_id)

    def _raise_timeout(_signum: int, _frame: Any) -> None:
        raise _RemoteCheckTimeout(f"Hugging Face metadata request timed out after {timeout_sec:g}s")

    try:
        old_handler = signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    except (AttributeError, ValueError):
        return _model_info(model_id)

    try:
        return _model_info(model_id)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve public OneVL checkpoint assets.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--asset-root")
    parser.add_argument("--asset", action="append", dest="assets", help="Resolve only this asset name; repeatable.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check-remote", action="store_true", help="Query Hugging Face metadata without downloading weights.")
    parser.add_argument("--remote-timeout-sec", type=float, default=30.0)
    parser.add_argument("--output-json")
    parser.add_argument("--export-env")
    args = parser.parse_args(argv)

    payload = resolve_onevl_assets(
        repo_root=args.repo_root,
        output_root=args.output_root,
        asset_root=args.asset_root,
        download=args.download,
        check_remote=args.check_remote,
        remote_timeout_sec=args.remote_timeout_sec,
        asset_names=args.assets,
    )
    written = write_onevl_asset_resolution(
        payload,
        output_json=args.output_json,
        export_env=args.export_env,
    )
    print(json.dumps({"format": FORMAT_VERSION, **written, "status": payload["status"]}, sort_keys=True))
    return 0 if payload["status"] == "ready" or not args.download else 2


if __name__ == "__main__":
    raise SystemExit(main())
