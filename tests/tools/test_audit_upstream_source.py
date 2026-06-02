import json
import tempfile
import unittest
from pathlib import Path

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE
from starVLA.tools.audit_upstream_source import (
    EXPECTED_SOURCE_EXPORT_POLICY,
    audit_upstream_source,
    main,
)


class AuditUpstreamSourceTest(unittest.TestCase):
    def _write_colavla_fixture(
        self,
        root: Path,
        *,
        upstream_repo_url: str = "https://github.com/pqh22/ColaVLA",
        source_export_policy: str = EXPECTED_SOURCE_EXPORT_POLICY,
    ) -> Path:
        source = root / COLAVLA_NUSCENES_RECIPE.upstream_root
        for item in COLAVLA_NUSCENES_RECIPE.required_files:
            path = source / item.relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {item.kind}\n", encoding="utf-8")
        (source / "LICENSE").write_text("MIT\n", encoding="utf-8")
        (source / "STARVLA_SOURCE.json").write_text(
            json.dumps(
                {
                    "algorithm": "colavla",
                    "license": "MIT",
                    "source_export_policy": source_export_policy,
                    "upstream_repo_url": upstream_repo_url,
                    "upstream_revision": "fixture-revision",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return source

    def test_audit_accepts_source_only_colavla_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_colavla_fixture(root)

            report = audit_upstream_source(algorithm="colavla", source_root=root)

        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["algorithm"], "colavla")
        self.assertEqual(report["missing_required_paths"], [])
        self.assertEqual(report["private_path_violations"], [])
        self.assertEqual(report["metadata"]["source_export_policy"], EXPECTED_SOURCE_EXPORT_POLICY)
        self.assertGreater(report["files_scanned"], 0)

    def test_audit_rejects_upstream_url_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_colavla_fixture(root, upstream_repo_url="https://github.com/example/fork")

            report = audit_upstream_source(algorithm="colavla", source_root=root)

        self.assertEqual(report["status"], "fail")
        self.assertIn("metadata_mismatch", {issue["kind"] for issue in report["issues"]})
        self.assertIn("upstream_repo_url", report["issues"][0]["message"])

    def test_audit_rejects_private_paths_and_data_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._write_colavla_fixture(root)
            (source / "projects" / "private_path.py").write_text(
                "path = '/remote/data/private/nuscenes'\n",
                encoding="utf-8",
            )
            (source / "data").mkdir()
            (source / "data" / "sample.pkl").write_text("not public\n", encoding="utf-8")

            report = audit_upstream_source(algorithm="colavla", source_root=root)

        self.assertEqual(report["status"], "fail")
        issue_kinds = {issue["kind"] for issue in report["issues"]}
        self.assertIn("private_path_marker", issue_kinds)
        self.assertIn("forbidden_artifact", issue_kinds)

    def test_cli_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_json = root / "audit.json"
            self._write_colavla_fixture(root)

            exit_code = main(
                [
                    "--algorithm",
                    "colavla",
                    "--source-root",
                    str(root),
                    "--output-json",
                    str(output_json),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "pass")


if __name__ == "__main__":
    unittest.main()
