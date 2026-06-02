import json
import os
import tempfile
import unittest
from pathlib import Path

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE
from starVLA.tools.sync_upstream_source import sync_upstream_source


class SyncUpstreamSourceTest(unittest.TestCase):
    def _write_colavla_fixture(self, root: Path) -> Path:
        source = root / COLAVLA_NUSCENES_RECIPE.upstream_root
        for item in COLAVLA_NUSCENES_RECIPE.required_files:
            path = source / item.relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {item.kind}\n", encoding="utf-8")
        (source / "LICENSE").write_text("MIT\n", encoding="utf-8")
        (source / "ckpts").mkdir()
        (source / "ckpts" / "model.pth").write_text("not a real checkpoint\n", encoding="utf-8")
        (source / "data").mkdir()
        (source / "data" / "nuscenes.pkl").write_text("not public\n", encoding="utf-8")
        (source / ".git").mkdir()
        (source / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (source / "STARVLA_SOURCE.json").write_text(
            json.dumps(
                {
                    "upstream_repo_url": "https://github.com/pqh22/ColaVLA",
                    "upstream_revision": "fixture-revision",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (source / "projects" / "keep.py").write_text("print('keep')\n", encoding="utf-8")
        try:
            (source / "absolute_private_link").symlink_to("/remote/data/private/checkpoint.pth")
        except OSError:
            pass
        return source

    def test_sync_copies_required_source_and_excludes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_root = Path(tmp) / "source"
            destination_root = Path(tmp) / "snapshot"
            self._write_colavla_fixture(source_root)

            result = sync_upstream_source(
                algorithm="colavla",
                source_root=source_root,
                destination_root=destination_root,
                clean=True,
            )

            destination = destination_root / COLAVLA_NUSCENES_RECIPE.upstream_root
            self.assertTrue((destination / COLAVLA_NUSCENES_RECIPE.train_entrypoint).exists())
            self.assertTrue((destination / "projects" / "keep.py").exists())
            self.assertFalse((destination / ".git").exists())
            self.assertFalse((destination / "ckpts" / "model.pth").exists())
            self.assertFalse((destination / "data" / "nuscenes.pkl").exists())
            self.assertGreater(result.files_copied, 0)
            self.assertIn("excluded_dir", result.skipped)

            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["algorithm"], "colavla")
            self.assertEqual(manifest["missing_required_paths"], [])
            self.assertEqual(manifest["source_revision"], "fixture-revision")
            self.assertEqual(manifest["source_remote"], "https://github.com/pqh22/ColaVLA")
            self.assertIn(".git", manifest["excluded_dir_names"])
            self.assertIn(".pth", manifest["excluded_suffixes"])
            self.assertNotIn("checkpoint.pth", "\n".join(str(path) for path in destination.rglob("*")))

    def test_sync_rejects_missing_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                sync_upstream_source(
                    algorithm="colavla",
                    source_root=Path(tmp) / "missing",
                    destination_root=Path(tmp) / "snapshot",
                )

    def test_sync_rejects_private_absolute_path_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_root = Path(tmp) / "source"
            destination_root = Path(tmp) / "snapshot"
            source = self._write_colavla_fixture(source_root)
            (source / "projects" / "private_path.py").write_text(
                "artifact = '/nfs/private/checkpoint.pth'\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "private absolute path"):
                sync_upstream_source(
                    algorithm="colavla",
                    source_root=source_root,
                    destination_root=destination_root,
                    clean=True,
                )

            manifest = json.loads(
                (destination_root / "starvla_upstream_source_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                manifest["private_path_violations"][0]["relative_path"],
                "projects/private_path.py",
            )

    def test_sync_rejects_unsupported_algorithm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                sync_upstream_source(
                    algorithm="unknown",
                    source_root=tmp,
                    destination_root=tmp,
                )


if __name__ == "__main__":
    unittest.main()
