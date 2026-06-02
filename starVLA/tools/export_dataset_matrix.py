"""Export the structured autonomous-driving dataset trainability matrix."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from starVLA.dataset_plan import DATASET_PLAN, markdown_table


def render_dataset_matrix(*, output_format: str = "markdown") -> str:
    if output_format == "markdown":
        return markdown_table(DATASET_PLAN)
    if output_format == "json":
        return json.dumps([asdict(entry) for entry in DATASET_PLAN], indent=2, sort_keys=True)
    raise ValueError(f"Unsupported output format: {output_format}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the StarVLA autonomous-driving dataset trainability matrix.")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Output format.")
    parser.add_argument("--output", help="Optional file path for the rendered matrix.")
    args = parser.parse_args(argv)

    rendered = render_dataset_matrix(output_format=args.format)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
