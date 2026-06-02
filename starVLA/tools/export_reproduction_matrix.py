"""Export the structured autonomous-driving reproduction matrix."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from starVLA.reproduction_plan import REPRODUCTION_PLAN, markdown_table


def render_reproduction_matrix(*, output_format: str = "markdown") -> str:
    if output_format == "markdown":
        return "\n\n".join(
            (
                markdown_table(REPRODUCTION_PLAN),
                "## Review Sources\n\n"
                "- `starVLA/reproduction_plan.py` is the source of truth for framework rows.\n"
                "- `starVLA/algorithm_coverage_plan.py` records algorithm-family coverage decisions.\n"
                "- `starVLA/algorithm_execution_plan.py` records dataset-gated implementation order.\n"
                "- `docs/starvla_drive_review_packet.md` is the generated review packet tying these rows to gates.",
            )
        )
    if output_format == "json":
        return json.dumps([asdict(entry) for entry in REPRODUCTION_PLAN], indent=2, sort_keys=True)
    raise ValueError(f"Unsupported output format: {output_format}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA autonomous-driving reproduction matrix.")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Output format.")
    parser.add_argument("--output", help="Optional output path.")
    args = parser.parse_args(argv)

    payload = render_reproduction_matrix(output_format=args.format)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
