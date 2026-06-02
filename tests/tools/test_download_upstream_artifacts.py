import tempfile
import unittest
from pathlib import Path

from starVLA.model.framework.reproductions.upstream_nuscenes_recipes import COLAVLA_NUSCENES_RECIPE
from starVLA.tools.download_upstream_artifacts import (
    download_artifact,
    expected_path,
    resolve_artifact,
)


class DownloadUpstreamArtifactsTest(unittest.TestCase):
    def test_resolves_colavla_released_checkpoint_metadata(self) -> None:
        artifact = resolve_artifact("colavla:colavla_released_checkpoint")

        self.assertEqual(artifact.repo_id, "pqh22/ColaVLA")
        self.assertEqual(artifact.repo_type, "dataset")
        self.assertEqual(artifact.filename, "final_weights/colavla_iter8790.pth")
        self.assertFalse(artifact.training_evidence_allowed)
        self.assertEqual(artifact, COLAVLA_NUSCENES_RECIPE.artifact("colavla_released_checkpoint"))

    def test_dry_run_is_public_safe_and_does_not_download(self) -> None:
        artifact = resolve_artifact("colavla:colavla_released_checkpoint")

        row = download_artifact(
            artifact,
            output_root="/tmp/starvla-artifacts",
            dry_run=True,
            verify_sha256=True,
        )

        self.assertEqual(row["status"], "dry_run")
        self.assertEqual(row["path"], "/tmp/starvla-artifacts/final_weights/colavla_iter8790.pth")
        self.assertFalse(row["training_evidence_allowed"])
        self.assertNotIn("/mnt/data", repr(row))
        self.assertNotIn("private-user-home", repr(row))

    def test_hf_endpoint_is_recorded_without_changing_artifact_identity(self) -> None:
        artifact = resolve_artifact("colavla:colavla_released_checkpoint")

        row = download_artifact(
            artifact,
            output_root="/tmp/starvla-artifacts",
            dry_run=True,
            verify_sha256=True,
            hf_endpoint="https://hf-mirror.com",
            retries=3,
            retry_sleep_seconds=0.0,
        )

        self.assertEqual(row["repo_id"], "pqh22/ColaVLA")
        self.assertEqual(row["filename"], "final_weights/colavla_iter8790.pth")
        self.assertEqual(row["expected_sha256"], artifact.sha256)
        self.assertEqual(row["hf_endpoint"], "https://hf-mirror.com")

    def test_existing_file_size_gate_can_skip_network(self) -> None:
        artifact = resolve_artifact("colavla:merge_trajproj_pretrain")
        with tempfile.TemporaryDirectory() as tmp:
            path = expected_path(tmp, artifact)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")

            row = download_artifact(
                artifact,
                output_root=tmp,
                dry_run=True,
                verify_sha256=False,
            )

        self.assertEqual(row["status"], "dry_run")
        self.assertTrue(row["path"].endswith("pretrain_weights/merge_trajproj.pth"))


if __name__ == "__main__":
    unittest.main()
