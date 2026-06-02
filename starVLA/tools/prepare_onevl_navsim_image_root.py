"""Prepare a OneVL-compatible NAVSIM image root.

Released OneVL NAVSIM JSON files reference images under
``navsim_v1.1_all/dataset/sensor_blobs/{test,trainval}``. Some DWC/OpenScene
mirrors store the same blobs as ``test_sensor_blobs/test`` and
``trainval_sensor_blobs/trainval``. This tool creates a small symlink shim so
the upstream JSON can run unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_onevl_navsim_image_root_v1"

SENSOR_BLOB_LINKS: tuple[tuple[str, str], ...] = (
    ("test_sensor_blobs/test", "navsim_v1.1_all/dataset/sensor_blobs/test"),
    ("trainval_sensor_blobs/trainval", "navsim_v1.1_all/dataset/sensor_blobs/trainval"),
)


def prepare_onevl_navsim_image_root(
    *,
    source_root: str | Path,
    output_root: str | Path,
    overwrite: bool = False,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Create OneVL's expected NAVSIM image path layout with symlinks."""

    source = Path(source_root)
    output = Path(output_root)
    links: list[dict[str, Any]] = []
    missing_sources: list[str] = []
    output.mkdir(parents=True, exist_ok=True)

    for source_rel, target_rel in SENSOR_BLOB_LINKS:
        source_path = source / source_rel
        target_path = output / target_rel
        if not source_path.exists():
            missing_sources.append(source_rel)
            links.append(_link_row(source_rel, target_rel, source_path, target_path, "missing_source"))
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists() or target_path.is_symlink():
            if not overwrite:
                links.append(_link_row(source_rel, target_rel, source_path, target_path, "already_exists"))
                continue
            _remove_existing(target_path)
        os.symlink(source_path, target_path, target_is_directory=True)
        links.append(_link_row(source_rel, target_rel, source_path, target_path, "linked"))

    payload = {
        "format": FORMAT_VERSION,
        "status": "ready" if not missing_sources else "blocked",
        "source_root": str(source),
        "output_root": str(output),
        "links": links,
        "missing_sources": missing_sources,
        "image_base_path": str(output),
        "claim_boundary": (
            "This only prepares a local path shim for upstream OneVL image references. "
            "It is not inference, training, or metric evidence."
        ),
    }
    if output_json is not None:
        path = Path(output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _link_row(source_rel: str, target_rel: str, source_path: Path, target_path: Path, status: str) -> dict[str, Any]:
    return {
        "source_rel": source_rel,
        "target_rel": target_rel,
        "source_path": str(source_path),
        "target_path": str(target_path),
        "status": status,
        "target_is_symlink": target_path.is_symlink(),
    }


def _remove_existing(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a OneVL-compatible NAVSIM image-root shim.")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)

    payload = prepare_onevl_navsim_image_root(
        source_root=args.source_root,
        output_root=args.output_root,
        overwrite=args.overwrite,
        output_json=args.output_json,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
