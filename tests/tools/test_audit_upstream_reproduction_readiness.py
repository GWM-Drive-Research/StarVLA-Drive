import json
import tempfile
import unittest
from pathlib import Path

from starVLA.external_vla_sources import ExternalVLASource
from starVLA.tools.audit_upstream_reproduction_readiness import (
    FORMAT_VERSION,
    build_upstream_reproduction_readiness,
    main,
    render_markdown_report,
    write_upstream_reproduction_readiness,
)


class AuditUpstreamReproductionReadinessTest(unittest.TestCase):
    def test_marks_full_repo_as_faithful_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_repo(
                root / "third_party" / "full",
                {
                    "LICENSE": "MIT\n",
                    "requirements.txt": "torch\n",
                    "configs/train.yaml": "dataset: nuscenes\n",
                    "tools/train.py": "print('train')\n",
                    "tools/eval_navsim.py": "print('eval')\n",
                    "README.md": "Weights are on HuggingFace. NAVSIM and nuScenes are supported.\n",
                },
            )

            report = build_upstream_reproduction_readiness(
                repo_root=root,
                sources=(self._source("FullSource", "third_party/full", "FullCompat"),),
                pending_sources=(),
            )

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["summary"]["faithful_candidates"], 1)
        row = report["source_rows"][0]
        self.assertTrue(row["clone_present"])
        self.assertEqual(row["readiness_status"], "faithful_candidate")
        self.assertIn("tools/train.py", row["training_entrypoints"])
        self.assertIn("tools/eval_navsim.py", row["evaluation_entrypoints"])
        self.assertEqual(row["checkpoint_signal"], "present")
        self.assertIn("NAVSIM/OpenScene", row["dataset_signals"])
        self.assertIn("nuScenes", row["dataset_signals"])

    def test_keeps_partial_and_pending_sources_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self._write_repo(
                root / "third_party" / "partial",
                {
                    "LICENSE": "MIT\n",
                    "requirements.txt": "torch\n",
                    "configs/eval.yaml": "dataset: navsim\n",
                    "eval_navsim.py": "print('eval')\n",
                    "README.md": "Checkpoint is pending.\n",
                },
            )

            report = build_upstream_reproduction_readiness(
                repo_root=root,
                sources=(self._source("PartialSource", "third_party/partial", "PartialCompat"),),
                pending_sources=(
                    self._source(
                        "PendingSource",
                        None,
                        None,
                        source_status="project_page_no_public_git_repo_found",
                    ),
                ),
            )

        self.assertEqual(report["summary"]["partial_candidates"], 1)
        self.assertEqual(report["summary"]["pending_public_code"], 1)
        row = report["source_rows"][0]
        self.assertEqual(row["readiness_status"], "partial_reproduction_candidate")
        self.assertIn("missing_training_entrypoint", row["blockers"])
        self.assertEqual(report["pending_rows"][0]["blockers"], ["pending_public_code"])

    def test_writes_json_and_markdown_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            json_path = root / "readiness.json"
            md_path = root / "readiness.md"
            report = build_upstream_reproduction_readiness(
                repo_root=root,
                sources=(self._source("MissingSource", "third_party/missing", "MissingCompat"),),
                pending_sources=(),
            )

            write_upstream_reproduction_readiness(report, output_json=json_path, output_md=md_path)

            persisted = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

        self.assertEqual(persisted["summary"]["missing_clones"], 1)
        self.assertIn("# Upstream VLA Reproduction Readiness", markdown)
        self.assertIn("MissingSource", markdown)
        self.assertIn("missing_clone", markdown)
        self.assertIn("Claim Boundary", render_markdown_report(report))

    def test_cli_writes_outputs_for_missing_default_clones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            json_path = root / "readiness.json"
            md_path = root / "readiness.md"

            exit_code = main(
                [
                    "--repo-root",
                    str(root),
                    "--output-json",
                    str(json_path),
                    "--output-md",
                    str(md_path),
                ]
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown_exists = md_path.exists()

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["format"], FORMAT_VERSION)
        self.assertEqual(payload["summary"]["cloned_sources"], 0)
        self.assertTrue(markdown_exists)

    @staticmethod
    def _source(
        name: str,
        clone_path: str | None,
        framework_name: str | None,
        *,
        source_status: str = "cloned_public_repo",
    ) -> ExternalVLASource:
        return ExternalVLASource(
            name=name,
            organization="Test Org",
            upstream_url="https://github.com/example/test",
            clone_path=clone_path,
            framework_name=framework_name,
            datasets=("NAVSIM", "nuScenes"),
            metric_gates=("NAVSIM PDMS",),
            source_status=source_status,
            implementation_status="test_status",
            notes="test fixture",
        )

    @staticmethod
    def _write_repo(path: Path, files: dict[str, str]) -> None:
        (path / ".git").mkdir(parents=True)
        for name, content in files.items():
            file_path = path / name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
