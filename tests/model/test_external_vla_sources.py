import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from starVLA.external_vla_sources import (
    OPEN_SOURCE_VLA_SOURCES,
    PENDING_VLA_SOURCES,
    clone_paths,
    framework_source_names,
    markdown_table,
)
from starVLA.reproduction_plan import framework_names
from starVLA.tools.audit_external_vla_sources import (
    build_external_vla_source_audit,
    render_markdown_audit,
)


class ExternalVLASourceTest(unittest.TestCase):
    def test_open_source_driving_sources_have_reviewable_mapping(self) -> None:
        source_names = {source.name for source in OPEN_SOURCE_VLA_SOURCES}

        self.assertIn("UniDriveVLA", source_names)
        self.assertIn("OneVL", source_names)
        self.assertIn("ReCogDrive", source_names)
        self.assertIn("MindDrive", source_names)
        self.assertIn("LightVLA", source_names)
        self.assertIn("DIVE", source_names)
        self.assertIn("StateTransformer-2", source_names)
        self.assertIn("EvoDriveVLA", source_names)
        self.assertIn("DriveVLA-W0", source_names)
        self.assertIn("VGGDrive", source_names)
        self.assertIn("ChainFlow-VLA", source_names)
        self.assertIn("DriveLaW", source_names)
        self.assertIn("DriveMRP", source_names)
        self.assertIn("WorldSplat", source_names)
        self.assertIn("Genesis", source_names)
        self.assertIn("DGGT", source_names)
        self.assertIn("DrivePI", source_names)
        self.assertIn("GenieDrive", source_names)
        self.assertIn("DeepSight", source_names)
        self.assertIn("GSDrive", source_names)
        self.assertIn("OneDrive", source_names)
        self.assertIn("AutoDrive-P3", source_names)
        self.assertIn("Drive My Way", source_names)
        self.assertIn("DynFlowDrive", source_names)
        self.assertIn("MindDriver", source_names)
        self.assertIn("MeanFuser", source_names)
        self.assertIn("doScenes-VLM-Planning", source_names)
        self.assertIn("HERMES++", source_names)
        self.assertIn("R3DPA", source_names)
        self.assertIn("SimScale", source_names)
        self.assertIn("RAD-2", source_names)
        self.assertIn("DVGT-2", source_names)
        self.assertIn("Alpamayo 1", source_names)
        self.assertIn("CoWVLA", source_names)
        self.assertIn("AutoDrive-R2", source_names)
        self.assertIn("FSDrive", source_names)
        self.assertIn("KnowVal", source_names)
        self.assertIn("ExploreVLA", source_names)
        self.assertIn("World4Drive", source_names)
        self.assertIn("DriveVLM", source_names)
        self.assertIn("DriveMoE", source_names)
        self.assertIn("WAM-Flow", source_names)
        self.assertIn("WAM-Diff", source_names)
        self.assertIn("CoReVLA", source_names)
        self.assertIn("ColaVLA", source_names)
        self.assertIn("OpenREAD", source_names)
        self.assertIn("AlphaDrive", source_names)
        self.assertIn("ReflectDrive", source_names)
        self.assertIn("UniWorldVLA", source_names)
        self.assertIn("SimLingo", source_names)
        self.assertIn("OpenTau", source_names)
        self.assertIn("DriveFine", source_names)
        self.assertIn("DriveDreamer-Policy", source_names)
        self.assertIn("SAMoE-VLA", source_names)
        self.assertIn("StyleVLA", source_names)
        self.assertIn("SparseOccVLA", source_names)
        self.assertIn("ResWorld", source_names)
        self.assertIn("VectorWorld", source_names)
        self.assertIn("WorldDrive", source_names)
        self.assertIn("SNG-VLA", source_names)
        self.assertIn("ELF-VLA", source_names)
        self.assertIn("VECTOR-Drive", source_names)
        for source in OPEN_SOURCE_VLA_SOURCES:
            with self.subTest(source=source.name):
                self.assertTrue(source.upstream_url.startswith("https://"))
                if source.clone_path is not None:
                    self.assertTrue(source.clone_path.startswith("third_party/"))
                self.assertTrue(source.datasets)
                self.assertTrue(source.metric_gates)

    def test_framework_mapped_sources_exist_in_reproduction_plan(self) -> None:
        planned = set(framework_names())

        for framework_name in framework_source_names():
            with self.subTest(framework_name=framework_name):
                self.assertIn(framework_name, planned)

    def test_pending_company_sources_are_not_marked_cloned(self) -> None:
        pending = {source.name: source for source in PENDING_VLA_SOURCES}

        self.assertIn("VLA-World", pending)
        self.assertIn("XPENG VLA 2.0 / X-World", pending)
        self.assertIn("DriveVLM-RL", pending)
        self.assertIn("Sim2Real-AD", pending)
        self.assertIn("UniDWM", pending)
        self.assertIn("GEM", pending)
        for source in pending.values():
            with self.subTest(source=source.name):
                self.assertIsNone(source.clone_path)
                self.assertTrue(
                    "no_public_git_repo" in source.source_status
                    or "no_open_code" in source.source_status
                    or "github_url_404" in source.source_status
                )

    def test_markdown_table_contains_claim_boundary_fields(self) -> None:
        table = markdown_table()

        self.assertIn("UniDriveVLA", table)
        self.assertIn("XPENG VLA 2.0 / X-World", table)
        self.assertIn("cloned_public_repo", table)
        self.assertIn("pending_public_code", table)

    def test_clone_paths_are_third_party_relative_paths(self) -> None:
        for path in clone_paths():
            with self.subTest(path=str(path)):
                self.assertEqual(path.parts[0], "third_party")

    def test_audit_detects_fake_local_clone_without_requiring_real_third_party(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            clone = root / "third_party" / "unidrivevla"
            clone.parent.mkdir(parents=True)
            subprocess.run(["git", "init", str(clone)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(clone), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(clone), "config", "user.name", "Test"], check=True)
            (clone / "LICENSE").write_text("test\n", encoding="utf-8")
            (clone / "README.md").write_text("test\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(clone), "add", "."], check=True)
            subprocess.run(["git", "-C", str(clone), "commit", "-m", "init"], check=True, capture_output=True)

            audit = build_external_vla_source_audit(
                repo_root=root,
                require_clones=True,
                sources=(OPEN_SOURCE_VLA_SOURCES[0],),
                pending_sources=(),
            )
            advisory = build_external_vla_source_audit(
                repo_root=root,
                require_clones=True,
                check_remote=True,
                remote_timeout=0.1,
                sources=(OPEN_SOURCE_VLA_SOURCES[0],),
                pending_sources=(),
            )
            strict = build_external_vla_source_audit(
                repo_root=root,
                require_clones=True,
                require_fresh=True,
                remote_timeout=0.1,
                sources=(OPEN_SOURCE_VLA_SOURCES[0],),
                pending_sources=(),
            )
            rendered = render_markdown_audit(audit)

        self.assertEqual(audit["status"], "pass")
        self.assertEqual(audit["summary"]["clones_present"], 1)
        self.assertEqual(audit["summary"]["remote_checked"], 0)
        self.assertEqual(audit["source_rows"][0]["remote_status"], "not_checked")
        self.assertEqual(advisory["status"], "pass")
        self.assertEqual(advisory["summary"]["remote_checked"], 1)
        self.assertEqual(advisory["summary"]["remote_unknown"], 1)
        self.assertEqual(advisory["summary"]["remote_not_fresh"], 1)
        self.assertEqual(strict["status"], "fail")
        self.assertEqual(strict["summary"]["remote_checked"], 1)
        self.assertEqual(strict["summary"]["remote_unknown"], 1)
        self.assertEqual(strict["summary"]["remote_not_fresh"], 1)
        self.assertEqual(strict["source_rows"][0]["remote_status"], "unknown")
        self.assertEqual(audit["source_rows"][0]["license_files"], ["LICENSE"])
        self.assertIn("Local Clone Audit", rendered)
        json.dumps(audit)

    def test_remote_freshness_check_reports_stale_clone_when_required(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            origin = root / "origin.git"
            work = root / "work"
            clone = root / "third_party" / "unidrivevla"
            subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
            subprocess.run(["git", "init", str(work)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(work), "config", "user.email", "test@example.com"], check=True)
            subprocess.run(["git", "-C", str(work), "config", "user.name", "Test"], check=True)
            (work / "README.md").write_text("one\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(work), "add", "."], check=True)
            subprocess.run(["git", "-C", str(work), "commit", "-m", "one"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(work), "branch", "-M", "main"], check=True)
            subprocess.run(["git", "-C", str(work), "remote", "add", "origin", str(origin)], check=True)
            subprocess.run(["git", "-C", str(work), "push", "-u", "origin", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(origin), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)
            subprocess.run(["git", "clone", str(origin), str(clone)], check=True, capture_output=True)

            fresh = build_external_vla_source_audit(
                repo_root=root,
                require_clones=True,
                check_remote=True,
                require_fresh=True,
                sources=(OPEN_SOURCE_VLA_SOURCES[0],),
                pending_sources=(),
            )

            (work / "README.md").write_text("two\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(work), "add", "."], check=True)
            subprocess.run(["git", "-C", str(work), "commit", "-m", "two"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(work), "push"], check=True, capture_output=True)

            stale = build_external_vla_source_audit(
                repo_root=root,
                require_clones=True,
                check_remote=True,
                require_fresh=True,
                sources=(OPEN_SOURCE_VLA_SOURCES[0],),
                pending_sources=(),
            )
            markdown = render_markdown_audit(stale)

        self.assertEqual(fresh["status"], "pass")
        self.assertEqual(fresh["summary"]["remote_up_to_date"], 1)
        self.assertEqual(fresh["summary"]["remote_not_fresh"], 0)
        self.assertEqual(fresh["source_rows"][0]["remote_status"], "up_to_date")
        self.assertEqual(stale["status"], "fail")
        self.assertEqual(stale["summary"]["remote_stale"], 1)
        self.assertEqual(stale["summary"]["remote_not_fresh"], 1)
        self.assertEqual(stale["source_rows"][0]["remote_status"], "stale")
        self.assertIn("Remote stale: 1", markdown)
        self.assertIn("Remote not fresh: 1", markdown)


if __name__ == "__main__":
    unittest.main()
