"""Audit cloned upstream VLA repos for faithful-reproduction readiness.

This audit is intentionally conservative. It detects repository surfaces that
make a faithful reproduction plausible, but it never promotes a compatibility
framework to a SOTA claim. Official metrics and reviewed recipes remain separate
release gates.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from starVLA.external_vla_sources import OPEN_SOURCE_VLA_SOURCES, PENDING_VLA_SOURCES, ExternalVLASource

FORMAT_VERSION = "starvla_upstream_reproduction_readiness_v1"
SKIP_DIRS = {
    ".git",
    ".github",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "outputs",
    "output",
    "checkpoints",
    "weights",
    "data",
    "dataset",
    "datasets",
}
TEXT_SUFFIXES = {
    ".md",
    ".rst",
    ".txt",
    ".py",
    ".sh",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ini",
    ".cfg",
}
TRAIN_PATTERNS = ("train", "finetune", "fine_tune", "sft", "pretrain", "main_train")
EVAL_PATTERNS = ("eval", "evaluate", "benchmark", "navsim", "bench2drive", "waymo", "nuscenes")
INFER_PATTERNS = ("infer", "inference", "demo", "predict")
CONFIG_PATTERNS = (".yaml", ".yml", ".json", ".toml", ".ini", ".cfg")
DEPENDENCY_NAMES = ("requirements", "environment", "pyproject.toml", "setup.py", "setup.cfg")
CHECKPOINT_PATTERNS = (
    "checkpoint",
    "weight",
    "weights",
    "ckpt",
    "safetensors",
    "huggingface",
    "modelscope",
    "pretrained",
)
DATASET_ALIASES = {
    "NAVSIM/OpenScene": ("navsim", "openscene"),
    "nuScenes": ("nuscenes", "nuScenes"),
    "Waymo E2E/WOD-E2E": ("waymo", "wod", "e2e"),
    "Bench2Drive": ("bench2drive", "carla"),
    "nuPlan": ("nuplan",),
    "PandaSet": ("pandaset",),
    "Argoverse 2": ("argoverse", "av2"),
    "KITTI-360": ("kitti", "kitti-360", "kitti360"),
}


def build_upstream_reproduction_readiness(
    *,
    repo_root: str | Path = ".",
    sources: Sequence[ExternalVLASource] = OPEN_SOURCE_VLA_SOURCES,
    pending_sources: Sequence[ExternalVLASource] = PENDING_VLA_SOURCES,
    max_depth: int = 5,
    max_files: int = 3000,
) -> dict[str, Any]:
    """Return a conservative readiness audit for cloned upstream repos."""

    root = Path(repo_root)
    rows = [
        _source_readiness_row(source, repo_root=root, max_depth=max_depth, max_files=max_files)
        for source in sources
    ]
    pending_rows = [_pending_source_row(source) for source in pending_sources]
    return {
        "format": FORMAT_VERSION,
        "status": "pass",
        "summary": _summary(rows=rows, pending_rows=pending_rows),
        "source_rows": rows,
        "pending_rows": pending_rows,
        "claim_boundary": (
            "faithful_candidate means the upstream checkout exposes enough recipe/eval/config surfaces "
            "to start a reproduction port. It is not a validated reproduction or SOTA claim."
        ),
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the readiness audit as Markdown."""

    summary = report["summary"]
    lines = [
        "# Upstream VLA Reproduction Readiness",
        "",
        f"- Cloned sources: {summary['cloned_sources']}/{summary['open_source_sources']}",
        f"- Faithful candidates: {summary['faithful_candidates']}",
        f"- Faithful candidates needing artifacts: {summary['faithful_candidates_needing_artifacts']}",
        f"- Partial candidates: {summary['partial_candidates']}",
        f"- Source-reference only: {summary['source_reference_only']}",
        f"- Pending public code: {summary['pending_public_code']}",
        "",
        "## Source Matrix",
        "",
        "| Source | Framework | Status | Train | Eval | Config | Checkpoint Signal | License | Blockers |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.get("source_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"{_escape(row['name'])} | "
            f"`{_escape(row.get('framework_name') or 'not_registered')}` | "
            f"`{_escape(row['readiness_status'])}` | "
            f"{_inline_paths(row['training_entrypoints'])} | "
            f"{_inline_paths(row['evaluation_entrypoints'])} | "
            f"{_inline_paths(row['config_files'])} | "
            f"`{_escape(row['checkpoint_signal'])}` | "
            f"{_inline_paths(row['license_files'])} | "
            f"{_inline_code_list(row['blockers'])} |"
        )
    lines.extend(
        (
            "",
            "## Pending Public Code",
            "",
            "| Source | Status | Upstream |",
            "| --- | --- | --- |",
        )
    )
    for row in report.get("pending_rows", ()):
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "| "
            f"{_escape(row['name'])} | "
            f"`{_escape(row['source_status'])}` | "
            f"{_escape(row['upstream_url'])} |"
        )
    lines.extend(("", "## Claim Boundary", "", str(report["claim_boundary"])))
    return "\n".join(lines) + "\n"


def write_upstream_reproduction_readiness(
    report: Mapping[str, Any],
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> None:
    """Write JSON and/or Markdown artifacts."""

    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if output_md is not None:
        path = Path(output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(report), encoding="utf-8")


def _source_readiness_row(
    source: ExternalVLASource,
    *,
    repo_root: Path,
    max_depth: int,
    max_files: int,
) -> dict[str, Any]:
    clone_path = source.clone_path or ""
    local_path = repo_root / clone_path if clone_path else None
    clone_present = bool(local_path and (local_path / ".git").exists())
    if not clone_present or local_path is None:
        return {
            "name": source.name,
            "framework_name": source.framework_name,
            "clone_path": clone_path,
            "clone_present": False,
            "head_revision": "not_cloned",
            "readiness_status": "missing_clone",
            "training_entrypoints": [],
            "evaluation_entrypoints": [],
            "inference_entrypoints": [],
            "config_files": [],
            "dependency_files": [],
            "license_files": [],
            "dataset_signals": [],
            "checkpoint_signal": "missing",
            "blockers": ["missing_clone"],
            "next_action": "clone upstream repository before reproduction review",
        }

    files = list(_iter_repo_files(local_path, max_depth=max_depth, max_files=max_files))
    readable_text = _readable_text(files, root=local_path)
    training = _matching_files(files, local_path, TRAIN_PATTERNS, suffixes=TEXT_SUFFIXES)
    evaluation = _matching_files(files, local_path, EVAL_PATTERNS, suffixes=TEXT_SUFFIXES)
    inference = _matching_files(files, local_path, INFER_PATTERNS, suffixes=TEXT_SUFFIXES)
    configs = _matching_suffixes(files, local_path, CONFIG_PATTERNS, limit=12)
    dependencies = _matching_names(files, local_path, DEPENDENCY_NAMES, limit=8)
    licenses = _license_files(local_path)
    datasets = _dataset_signals(source=source, text_blobs=readable_text, files=files, root=local_path)
    checkpoint_signal = "present" if _has_checkpoint_signal(readable_text, files, local_path) else "missing"
    blockers = _blockers(
        source=source,
        training=training,
        evaluation=evaluation,
        configs=configs,
        dependencies=dependencies,
        licenses=licenses,
        checkpoint_signal=checkpoint_signal,
    )
    readiness = _readiness_status(blockers)
    return {
        "name": source.name,
        "organization": source.organization,
        "upstream_url": source.upstream_url,
        "framework_name": source.framework_name,
        "clone_path": clone_path,
        "clone_present": True,
        "head_revision": _git_head(local_path),
        "readiness_status": readiness,
        "training_entrypoints": training,
        "evaluation_entrypoints": evaluation,
        "inference_entrypoints": inference,
        "config_files": configs,
        "dependency_files": dependencies,
        "license_files": licenses,
        "dataset_signals": datasets,
        "checkpoint_signal": checkpoint_signal,
        "blockers": blockers,
        "next_action": _next_action(readiness, blockers),
    }


def _pending_source_row(source: ExternalVLASource) -> dict[str, Any]:
    return {
        "name": source.name,
        "organization": source.organization,
        "upstream_url": source.upstream_url,
        "framework_name": source.framework_name,
        "source_status": source.source_status,
        "blockers": ["pending_public_code"],
    }


def _summary(*, rows: Sequence[Mapping[str, Any]], pending_rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "open_source_sources": len(rows),
        "cloned_sources": sum(bool(row.get("clone_present")) for row in rows),
        "registered_frameworks": sum(bool(row.get("framework_name")) for row in rows),
        "faithful_candidates": sum(row.get("readiness_status") == "faithful_candidate" for row in rows),
        "faithful_candidates_needing_artifacts": sum(
            row.get("readiness_status") == "faithful_candidate_needs_artifacts"
            for row in rows
        ),
        "partial_candidates": sum(row.get("readiness_status") == "partial_reproduction_candidate" for row in rows),
        "source_reference_only": sum(row.get("readiness_status") == "source_reference_only" for row in rows),
        "missing_clones": sum(row.get("readiness_status") == "missing_clone" for row in rows),
        "pending_public_code": len(pending_rows),
    }


def _iter_repo_files(root: Path, *, max_depth: int, max_files: int) -> Iterable[Path]:
    yielded = 0
    root_depth = len(root.parts)
    for current_root, dirnames, filenames in os.walk(root):
        current = Path(current_root)
        depth = len(current.parts) - root_depth
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if dirname not in SKIP_DIRS and not dirname.startswith(".")
        ]
        if depth >= max_depth:
            dirnames[:] = []
        for filename in sorted(filenames):
            if yielded >= max_files:
                return
            path = current / filename
            if path.is_file():
                yielded += 1
                yield path


def _readable_text(files: Sequence[Path], *, root: Path, max_bytes: int = 128_000) -> dict[str, str]:
    output: dict[str, str] = {}
    for path in files:
        if path.suffix.lower() not in TEXT_SUFFIXES and not path.name.lower().startswith("readme"):
            continue
        try:
            if path.stat().st_size > max_bytes:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        output[_rel(path, root)] = text.lower()
    return output


def _matching_files(
    files: Sequence[Path],
    root: Path,
    patterns: Sequence[str],
    *,
    suffixes: set[str],
    limit: int = 10,
) -> list[str]:
    matches: list[str] = []
    for path in files:
        name = path.name.lower()
        if path.suffix.lower() not in suffixes and not name.startswith("readme"):
            continue
        if any(pattern in name for pattern in patterns):
            matches.append(_rel(path, root))
        if len(matches) >= limit:
            break
    return sorted(matches)


def _matching_suffixes(files: Sequence[Path], root: Path, suffixes: Sequence[str], *, limit: int) -> list[str]:
    matches = [_rel(path, root) for path in files if path.suffix.lower() in suffixes]
    return sorted(matches)[:limit]


def _matching_names(files: Sequence[Path], root: Path, names: Sequence[str], *, limit: int) -> list[str]:
    matches = [
        _rel(path, root)
        for path in files
        if any(path.name.lower().startswith(name) or path.name.lower() == name for name in names)
    ]
    return sorted(matches)[:limit]


def _license_files(path: Path) -> list[str]:
    return sorted(
        _rel(item, path)
        for item in path.iterdir()
        if item.is_file() and item.name.lower().startswith("license")
    )


def _dataset_signals(
    *,
    source: ExternalVLASource,
    text_blobs: Mapping[str, str],
    files: Sequence[Path],
    root: Path,
) -> list[str]:
    haystack = "\n".join((*text_blobs.values(), *(_rel(path, root).lower() for path in files)))
    observed: list[str] = []
    for dataset, aliases in DATASET_ALIASES.items():
        if dataset in source.datasets or any(alias.lower() in haystack for alias in aliases):
            observed.append(dataset)
    return sorted(observed)


def _has_checkpoint_signal(text_blobs: Mapping[str, str], files: Sequence[Path], root: Path) -> bool:
    haystack = "\n".join((*text_blobs.values(), *(_rel(path, root).lower() for path in files)))
    return any(pattern in haystack for pattern in CHECKPOINT_PATTERNS)


def _blockers(
    *,
    source: ExternalVLASource,
    training: Sequence[str],
    evaluation: Sequence[str],
    configs: Sequence[str],
    dependencies: Sequence[str],
    licenses: Sequence[str],
    checkpoint_signal: str,
) -> list[str]:
    blockers: list[str] = []
    if source.framework_name is None:
        blockers.append("no_starvla_framework_mapping")
    if not licenses:
        blockers.append("missing_license_file")
    if not dependencies:
        blockers.append("missing_dependency_manifest")
    if not training:
        blockers.append("missing_training_entrypoint")
    if not evaluation:
        blockers.append("missing_evaluation_entrypoint")
    if not configs:
        blockers.append("missing_config_surface")
    if checkpoint_signal != "present":
        blockers.append("missing_checkpoint_or_weight_signal")
    return blockers


def _readiness_status(blockers: Sequence[str]) -> str:
    hard = {
        "no_starvla_framework_mapping",
        "missing_training_entrypoint",
        "missing_evaluation_entrypoint",
        "missing_config_surface",
    }
    if not blockers:
        return "faithful_candidate"
    if not any(blocker in hard for blocker in blockers):
        return "faithful_candidate_needs_artifacts"
    if "missing_training_entrypoint" in blockers and "missing_evaluation_entrypoint" in blockers:
        return "source_reference_only"
    return "partial_reproduction_candidate"


def _next_action(readiness: str, blockers: Sequence[str]) -> str:
    if readiness == "faithful_candidate":
        return "draft StarVLA recipe override and run official metric gate"
    if "missing_training_entrypoint" in blockers:
        return "port available inference/eval code first, then wait for or reconstruct training recipe"
    if "missing_evaluation_entrypoint" in blockers:
        return "bind upstream training/config surface to StarVLA official eval adapter"
    if "missing_config_surface" in blockers:
        return "write explicit StarVLA config mapping before training"
    return "collect missing license/checkpoint/eval artifacts before claim review"


def _git_head(path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _inline_paths(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in list(values)[:4])


def _inline_code_list(values: object) -> str:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        return "none"
    return "<br>".join(f"`{_escape(value)}`" for value in values)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit cloned upstream repos for reproduction readiness.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--max-files", type=int, default=3000)
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    report = build_upstream_reproduction_readiness(
        repo_root=args.repo_root,
        max_depth=args.max_depth,
        max_files=args.max_files,
    )
    write_upstream_reproduction_readiness(report, output_json=args.output_json, output_md=args.output_md)
    if not args.output_json and not args.output_md:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
