"""Build an index that groups trainability artifacts for downstream audits."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

FORMAT_VERSION = "starvla_trainability_artifact_index_v1"


def build_trainability_artifact_index(
    artifacts: Sequence[str | Path],
    *,
    description: str = "",
    require_exists: bool = False,
) -> dict[str, Any]:
    """Return a small index understood by coverage/readiness audit tools."""

    if not artifacts:
        raise ValueError("at least one trainability artifact is required")
    artifact_paths = [str(Path(artifact).expanduser()) for artifact in artifacts]
    if require_exists:
        missing = [path for path in artifact_paths if not Path(path).exists()]
        if missing:
            raise FileNotFoundError(f"missing trainability artifact(s): {missing}")
    return {
        "format": FORMAT_VERSION,
        "summary": {
            "artifact_count": len(artifact_paths),
            "trainability_artifacts": artifact_paths,
        },
        "description": description,
        "claim_boundary": (
            "This index only groups trainability artifacts. Downstream audit tools still validate "
            "row status, finite loss, backward pass, parameter update, and required trainability scope."
        ),
    }


def write_trainability_artifact_index(payload: dict[str, Any], output: str | Path) -> None:
    """Write an artifact index JSON file."""

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a StarVLA trainability artifact index.")
    parser.add_argument("--trainability-artifact", action="append", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--require-exists", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    payload = build_trainability_artifact_index(
        args.trainability_artifact,
        description=args.description,
        require_exists=args.require_exists,
    )
    write_trainability_artifact_index(payload, args.output)
    print(json.dumps({"artifacts": payload["summary"]["artifact_count"], "output": args.output}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
