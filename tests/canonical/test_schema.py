import tempfile
import unittest
from pathlib import Path

import numpy as np

from starVLA.canonical import (
    AgentState,
    CameraFrame,
    CanonicalDrivingWindow,
    DrivingSchemaError,
    EgoState,
    FutureAgentTrajectory,
    ManifestRecord,
    TrajectoryTarget,
    assert_valid_window,
    read_manifest,
    read_window,
    validate_manifest_record,
    write_manifest,
    write_window,
)


def make_window() -> CanonicalDrivingWindow:
    camera = CameraFrame(
        name="front",
        image=np.zeros((8, 16, 3), dtype=np.uint8),
        intrinsics=np.eye(3, dtype=np.float32),
        extrinsics=np.eye(4, dtype=np.float32),
        timestamp_ns=100,
    )
    target = TrajectoryTarget(
        values=np.zeros((4, 6), dtype=np.float32),
        mask=np.ones((4,), dtype=bool),
        dt_s=0.5,
    )
    return CanonicalDrivingWindow(
        dataset="unit",
        split="train",
        scene_id="scene-1",
        sample_id="sample-1",
        timestamp_ns=100,
        cameras=(camera,),
        ego=EgoState(pose_xy_yaw=np.array([0.0, 0.0, 0.0]), velocity_mps=3.0),
        target=target,
        navigation_text="follow the route",
        ego_history_xy_yaw=np.zeros((2, 3), dtype=np.float32),
    )


class CanonicalDrivingSchemaTest(unittest.TestCase):
    def test_valid_window_exposes_action_and_camera_contract(self) -> None:
        window = make_window()

        self.assertEqual(window.action_horizon, 4)
        self.assertEqual(window.action_dim, 6)
        self.assertEqual(window.camera_names, ("front",))
        assert_valid_window(window)

    def test_arrays_are_read_only(self) -> None:
        window = make_window()

        with self.assertRaises(ValueError):
            window.target.values[0, 0] = 1.0

    def test_invalid_target_mask_shape_fails_fast(self) -> None:
        with self.assertRaises(DrivingSchemaError):
            TrajectoryTarget(values=np.zeros((4, 6)), mask=np.ones((3,), dtype=bool))

    def test_duplicate_camera_names_fail_fast(self) -> None:
        camera = CameraFrame(
            name="front",
            image=np.zeros((8, 16, 3), dtype=np.uint8),
        )
        target = TrajectoryTarget(
            values=np.zeros((4, 6), dtype=np.float32),
            mask=np.ones((4,), dtype=bool),
        )

        with self.assertRaises(DrivingSchemaError):
            CanonicalDrivingWindow(
                dataset="unit",
                split="train",
                scene_id="scene-1",
                sample_id="sample-1",
                timestamp_ns=100,
                cameras=(camera, camera),
                ego=EgoState(pose_xy_yaw=np.array([0.0, 0.0, 0.0]), velocity_mps=3.0),
                target=target,
            )

    def test_manifest_round_trip(self) -> None:
        record = ManifestRecord(
            sample_id="sample-1",
            dataset="unit",
            split="train",
            scene_id="scene-1",
            timestamp_ns=100,
            sensor_paths={"front": "images/front.jpg"},
            action_horizon=4,
            action_dim=6,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "manifest.jsonl"
            count = write_manifest([record], path)
            loaded = read_manifest(path)

        self.assertEqual(count, 1)
        self.assertEqual(loaded, [record])

    def test_future_agent_trajectory_round_trips_through_window_json(self) -> None:
        window = make_window()
        future_agents = FutureAgentTrajectory(
            boxes_xy_yaw_lw=np.asarray(
                [
                    [[2.0, 0.0, 0.0, 4.0, 2.0]],
                    [[3.0, 0.0, 0.0, 4.0, 2.0]],
                ],
                dtype=np.float32,
            ),
            mask=np.ones((2, 1), dtype=bool),
            classes=("vehicle.car",),
            track_ids=("agent-1",),
            dt_s=0.5,
        )
        window = CanonicalDrivingWindow(
            dataset=window.dataset,
            split=window.split,
            scene_id=window.scene_id,
            sample_id=window.sample_id,
            timestamp_ns=window.timestamp_ns,
            cameras=window.cameras,
            ego=window.ego,
            target=window.target,
            future_agents=future_agents,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "window.json"
            write_window(window, path)
            loaded = read_window(path)

        self.assertIsNotNone(loaded.future_agents)
        assert loaded.future_agents is not None
        self.assertEqual(loaded.future_agents.horizon, 2)
        self.assertEqual(loaded.future_agents.max_agents, 1)
        self.assertEqual(loaded.future_agents.classes, ("vehicle.car",))
        self.assertFalse(loaded.future_agents.boxes_xy_yaw_lw.flags.writeable)

    def test_empty_agent_tensors_round_trip_through_window_json(self) -> None:
        window = make_window()
        empty_agents = AgentState(
            boxes_xy_yaw_lw=np.zeros((0, 5), dtype=np.float32),
            velocities_xy=np.zeros((0, 2), dtype=np.float32),
            classes=(),
            track_ids=(),
            frame="ego",
        )
        empty_future_agents = FutureAgentTrajectory(
            boxes_xy_yaw_lw=np.zeros((4, 0, 5), dtype=np.float32),
            mask=np.zeros((4, 0), dtype=bool),
            classes=(),
            track_ids=(),
            velocities_xy=np.zeros((4, 0, 2), dtype=np.float32),
            dt_s=0.5,
        )
        window = CanonicalDrivingWindow(
            dataset=window.dataset,
            split=window.split,
            scene_id=window.scene_id,
            sample_id=window.sample_id,
            timestamp_ns=window.timestamp_ns,
            cameras=window.cameras,
            ego=window.ego,
            target=window.target,
            agents=empty_agents,
            future_agents=empty_future_agents,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "window.json"
            write_window(window, path)
            loaded = read_window(path)

        self.assertIsNotNone(loaded.agents)
        self.assertIsNotNone(loaded.future_agents)
        assert loaded.agents is not None
        assert loaded.future_agents is not None
        self.assertEqual(loaded.agents.boxes_xy_yaw_lw.shape, (0, 5))
        self.assertEqual(loaded.agents.velocities_xy.shape, (0, 2))
        self.assertEqual(loaded.future_agents.boxes_xy_yaw_lw.shape, (4, 0, 5))
        self.assertEqual(loaded.future_agents.mask.shape, (4, 0))
        self.assertEqual(loaded.future_agents.velocities_xy.shape, (4, 0, 2))

    def test_manifest_validator_warns_on_sparse_record(self) -> None:
        record = ManifestRecord(
            sample_id="sample-1",
            dataset="unit",
            split="train",
            scene_id="scene-1",
            timestamp_ns=100,
        )

        issues = validate_manifest_record(record)

        self.assertGreaterEqual(len(issues), 1)
        self.assertEqual(issues[0].field, "window_path")



if __name__ == "__main__":
    unittest.main()
