"""Download declared upstream reproduction artifacts.

The artifact metadata lives in typed StarVLA reproduction recipes. This tool is
only a public-safe downloader and verifier; it does not make training or SOTA
claims for released final checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import (
    COLAVLA_NUSCENES_RECIPE,
    UpstreamArtifact,
)

RECIPES = {
    "colavla": COLAVLA_NUSCENES_RECIPE,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_choices() -> tuple[str, ...]:
    choices: list[str] = []
    for recipe_name, recipe in RECIPES.items():
        choices.extend(f"{recipe_name}:{artifact.name}" for artifact in recipe.artifacts)
    return tuple(sorted(choices))


def resolve_artifact(spec: str) -> UpstreamArtifact:
    """Resolve ``recipe:artifact`` into an artifact record."""

    try:
        recipe_name, artifact_name = spec.split(":", 1)
    except ValueError as exc:
        raise ValueError(f"artifact must use recipe:name format, got {spec!r}") from exc
    try:
        recipe = RECIPES[recipe_name]
    except KeyError as exc:
        raise ValueError(f"unknown recipe {recipe_name!r}") from exc
    return recipe.artifact(artifact_name)


def expected_path(output_root: str | Path, artifact: UpstreamArtifact) -> Path:
    """Return the local path where an artifact should live."""

    return Path(output_root) / artifact.filename


def render_artifact_row(
    artifact: UpstreamArtifact,
    *,
    output_root: str | Path,
    status: str,
    path: str | Path | None = None,
    verified_sha256: str | None = None,
    hf_endpoint: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable artifact status row."""

    resolved_path = Path(path) if path is not None else expected_path(output_root, artifact)
    return {
        "name": artifact.name,
        "repo_id": artifact.repo_id,
        "repo_type": artifact.repo_type,
        "filename": artifact.filename,
        "path": str(resolved_path),
        "purpose": artifact.purpose,
        "training_evidence_allowed": artifact.training_evidence_allowed,
        "expected_size_bytes": artifact.size_bytes,
        "expected_sha256": artifact.sha256,
        "verified_sha256": verified_sha256,
        "hf_endpoint": hf_endpoint or "",
        "status": status,
    }


def download_artifact(
    artifact: UpstreamArtifact,
    *,
    output_root: str | Path,
    dry_run: bool,
    verify_sha256: bool,
    hf_endpoint: str | None = None,
    retries: int = 1,
    retry_sleep_seconds: float = 30.0,
) -> dict[str, Any]:
    """Download one artifact with optional checksum verification."""

    path = expected_path(output_root, artifact)
    if dry_run:
        return render_artifact_row(
            artifact,
            output_root=output_root,
            status="dry_run",
            path=path,
            hf_endpoint=hf_endpoint,
        )
    if path.exists() and path.stat().st_size == artifact.size_bytes:
        digest = _sha256(path) if verify_sha256 else None
        status = "exists_verified" if digest == artifact.sha256 or not verify_sha256 else "exists_checksum_mismatch"
        return render_artifact_row(
            artifact,
            output_root=output_root,
            status=status,
            path=path,
            verified_sha256=digest,
            hf_endpoint=hf_endpoint,
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to download upstream artifacts") from exc
    if retries < 1:
        raise ValueError("retries must be >= 1")
    downloaded: Path | None = None
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=artifact.repo_id,
                    repo_type=artifact.repo_type,
                    filename=artifact.filename,
                    local_dir=str(output_root),
                    endpoint=hf_endpoint,
                )
            )
            break
        except Exception as exc:  # pragma: no cover - network failure path.
            last_error = exc
            if attempt == retries:
                break
            time.sleep(retry_sleep_seconds)
    if downloaded is None:
        raise RuntimeError(f"failed to download {artifact.name} after {retries} attempt(s)") from last_error
    digest = _sha256(downloaded) if verify_sha256 else None
    if verify_sha256 and digest != artifact.sha256:
        return render_artifact_row(
            artifact,
            output_root=output_root,
            status="downloaded_checksum_mismatch",
            path=downloaded,
            verified_sha256=digest,
            hf_endpoint=hf_endpoint,
        )
    return render_artifact_row(
        artifact,
        output_root=output_root,
        status="downloaded",
        path=downloaded,
        verified_sha256=digest,
        hf_endpoint=hf_endpoint,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", choices=_artifact_choices(), required=True)
    parser.add_argument("--output-root", required=True, help="Destination root for upstream artifact files.")
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        help=(
            "Optional Hugging Face endpoint or verified mirror. The artifact is "
            "still identified by the recipe repo/path and can be sha256-gated."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--retries", type=int, default=1, help="Download attempts before failing.")
    parser.add_argument("--retry-sleep-seconds", type=float, default=30.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    artifact = resolve_artifact(args.artifact)
    row = download_artifact(
        artifact,
        output_root=args.output_root,
        dry_run=args.dry_run,
        verify_sha256=args.verify_sha256,
        hf_endpoint=args.hf_endpoint,
        retries=args.retries,
        retry_sleep_seconds=args.retry_sleep_seconds,
    )
    print(json.dumps(row, indent=2, sort_keys=True))
    if row["status"].endswith("checksum_mismatch"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
