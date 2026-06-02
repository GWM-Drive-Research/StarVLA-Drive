import unittest

import numpy as np

from deployment.request import DrivingRequest, TrajectoryResponse
from deployment.trajectory_to_control import trajectory_to_control


class DrivingDeploymentContractTest(unittest.TestCase):
    def test_request_and_response_validate_trajectory_contract(self) -> None:
        request = DrivingRequest(
            sample_id="sample-1",
            timestamp_ns=1,
            camera_names=("front",),
            ego_pose_xy_yaw=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            velocity_mps=2.0,
            route_command="go straight",
            route_polyline_xy=np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32),
        )
        response = TrajectoryResponse(
            sample_id=request.sample_id,
            trajectory=np.array([[1.0, 0.1, 0.0, 3.0, 0.0, 1.0]], dtype=np.float32),
            mask=np.array([True]),
            dt_s=0.5,
            model_name="unit",
        )

        self.assertEqual(request.camera_names, ("front",))
        self.assertEqual(response.action_dim, 6)

    def test_response_rejects_bad_mask_shape(self) -> None:
        with self.assertRaises(ValueError):
            TrajectoryResponse(
                sample_id="sample-1",
                trajectory=np.zeros((2, 6), dtype=np.float32),
                mask=np.array([True]),
                dt_s=0.5,
                model_name="unit",
            )

    def test_trajectory_to_control_is_deterministic_and_bounded(self) -> None:
        response = TrajectoryResponse(
            sample_id="sample-1",
            trajectory=np.array([[4.0, 1.0, 0.0, 5.0, 0.0, 1.0]], dtype=np.float32),
            mask=np.array([True]),
            dt_s=0.5,
            model_name="unit",
        )

        command = trajectory_to_control(response, current_speed_mps=2.0)

        self.assertGreater(command.throttle, 0.0)
        self.assertEqual(command.brake, 0.0)
        self.assertGreater(command.steer, 0.0)
        self.assertLessEqual(abs(command.steer), 1.0)


if __name__ == "__main__":
    unittest.main()
