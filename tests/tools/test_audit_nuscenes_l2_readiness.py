import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.canonical import CameraFrame, CanonicalDrivingWindow, EgoState, ManifestRecord, TrajectoryTarget
from starVLA.canonical.manifest import write_manifest, write_window
from starVLA.tools.audit_nuscenes_l2_readiness import FORMAT_VERSION, audit_nuscenes_l2_readiness


def _write_manifest_with_targets(root: Path, name: str, targets: list[np.ndarray]) -> Path:
    records: list[ManifestRecord] = []
    for idx, target in enumerate(targets):
        window = CanonicalDrivingWindow(
            dataset="nuscenes",
            split=name,
            scene_id="scene",
            sample_id=f"{name}-{idx}",
            timestamp_ns=idx,
            cameras=(CameraFrame(name="cam_front", image=np.zeros((2, 2, 3), dtype=np.uint8)),),
            ego=EgoState(pose_xy_yaw=np.zeros(3, dtype=np.float32), velocity_mps=0.0),
            target=TrajectoryTarget(
                values=np.asarray(target, dtype=np.float32),
                mask=np.ones(target.shape[0], dtype=np.bool_),
                dt_s=0.5,
                dimensions=("x", "y", "yaw"),
            ),
        )
        window_path = root / name / "windows" / f"{idx}.json"
        write_window(window, window_path)
        records.append(
            ManifestRecord(
                sample_id=window.sample_id,
                dataset=window.dataset,
                split=window.split,
                scene_id=window.scene_id,
                timestamp_ns=window.timestamp_ns,
                window_path=str(window_path.relative_to(root / name)),
                action_horizon=window.action_horizon,
                action_dim=window.action_dim,
            )
        )
    manifest_path = root / name / "manifest.jsonl"
    write_manifest(records, manifest_path)
    return manifest_path


class AuditNuScenesL2ReadinessTest(unittest.TestCase):
    def test_audit_fails_artifact_that_does_not_beat_timestep_mean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            train_manifest = _write_manifest_with_targets(
                root,
                "train",
                [
                    np.asarray([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float32),
                    np.asarray([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float32),
                ],
            )
            val_manifest = _write_manifest_with_targets(
                root,
                "val",
                [np.asarray([[3.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32)],
            )
            artifact = root / "metrics.json"
            artifact.write_text(
                json.dumps(
                    {
                        "framework": "OpenDriveVLACompat",
                        "records": 1,
                        "l2_avg": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            report = audit_nuscenes_l2_readiness(
                train_manifest=train_manifest,
                train_window_root=root / "train",
                val_manifest=val_manifest,
                val_window_root=root / "val",
                metric_artifacts=[artifact],
                min_relative_improvement=0.05,
            )

        self.assertEqual(report["format"], FORMAT_VERSION)
        self.assertEqual(report["summary"]["status"], "fail")
        self.assertEqual(report["rows"][0]["status"], "fail")
        self.assertEqual(report["baselines"]["train_timestep_mean"]["l2_avg"], 1.0)


if __name__ == "__main__":
    unittest.main()
