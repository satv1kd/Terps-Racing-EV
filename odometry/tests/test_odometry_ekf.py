from contextlib import redirect_stdout
from io import StringIO
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from odometry_ekf import GpsPosition, PlanarEKF, main
from sensor_readout import WHEELS


def sample(timestamp_ns, speed=0.0, yaw_rate=0.0, acceleration=0.0):
    radius = 0.18
    wheelbase = 1.6
    steer = math.atan2(wheelbase * yaw_rate, speed) if speed else 0.0
    return {
        "wheel_state_timestamp_ns": timestamp_ns,
        "wheel_speed_rpm": {
            wheel: 60 * speed / (math.tau * radius * (math.cos(steer) if wheel[0] == "f" else 1))
            for wheel in WHEELS
        },
        "steering_angle_rad": {wheel: -steer if wheel[0] == "f" else 0.0 for wheel in WHEELS},
        "imu": {
            "timestamp_ns": timestamp_ns,
            "angular_velocity_rad_s": {"z": yaw_rate},
            "linear_acceleration_m_s2": {"x": acceleration, "y": speed * yaw_rate, "z": -9.81},
            "orientation_xyzw": {"x": 0.0, "y": 0.0, "z": 1.0, "w": 0.0},
        },
    }


class PlanarEKFTest(unittest.TestCase):
    def setUp(self):
        self.filter = PlanarEKF(wheel_radius_m=0.18, wheelbase_m=1.6)

    def test_tracks_a_constant_radius_left_turn_in_the_start_frame(self):
        for step in range(101):
            estimate = self.filter.update(sample(1 + step * 20_000_000, speed=3.0, yaw_rate=0.4))

        self.assertAlmostEqual(estimate["x_m"], 7.5 * math.sin(0.8), delta=0.02)
        self.assertAlmostEqual(estimate["y_m"], 7.5 * (1 - math.cos(0.8)), delta=0.02)
        self.assertAlmostEqual(estimate["yaw_rad"], 0.8, delta=0.01)
        np.testing.assert_allclose(self.filter.covariance, self.filter.covariance.T, atol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(self.filter.covariance).min(), -1e-12)

    def test_tracks_acceleration_along_a_straight_line(self):
        for step in range(101):
            estimate = self.filter.update(
                sample(1 + step * 20_000_000, speed=step * 0.04, acceleration=2.0)
            )

        self.assertAlmostEqual(estimate["x_m"], 4.0, delta=0.02)
        self.assertAlmostEqual(estimate["speed_m_s"], 4.0, delta=0.02)
        self.assertAlmostEqual(estimate["yaw_rad"], 0.0, delta=0.01)

    def test_duplicate_packet_does_not_shrink_covariance(self):
        first = sample(1)
        self.filter.update(first)
        covariance = self.filter.covariance.copy()

        self.assertIsNone(self.filter.update(first))
        np.testing.assert_array_equal(self.filter.covariance, covariance)

    def test_rejects_clock_reversal_and_unsafe_time_gap(self):
        self.filter.update(sample(1_000_000_000))
        with self.assertRaisesRegex(ValueError, "backward"):
            self.filter.update(sample(999_999_999))
        with self.assertRaisesRegex(ValueError, "gap"):
            self.filter.update(sample(2_000_000_000))

    def test_wheelspin_does_not_instantly_move_a_stationary_car(self):
        self.filter.update(sample(1))
        slipped = sample(50_000_001, speed=15.0)
        estimate = self.filter.update(slipped)

        self.assertLess(abs(estimate["speed_m_s"]), 0.1)
        self.assertLess(abs(estimate["x_m"]), 0.01)

    def test_gps_reduces_drift_without_changing_the_start_frame(self):
        aided = PlanarEKF(wheel_radius_m=0.18, wheelbase_m=1.6)
        baseline = PlanarEKF(wheel_radius_m=0.18, wheelbase_m=1.6, use_gps=False)
        for step in range(601):
            distance_m = step * 0.02
            packet = sample(1 + step * 20_000_000, speed=1.1)
            # A car traveling east still reports displacement along its local X axis.
            packet["gps"] = {
                "timestamp_ns": 1 + (step // 5) * 100_000_000,
                "latitude_deg": 0.0,
                "longitude_deg": math.degrees((step // 5) * 0.1 / 6_378_137),
                "horizontal_accuracy_m": 0.05,
            }
            with_gps = aided.update(packet)
            without_gps = baseline.update(packet)
            if step == 0:
                self.assertEqual((with_gps["x_m"], with_gps["y_m"], with_gps["yaw_rad"]), (0, 0, 0))

        self.assertGreater(abs(without_gps["x_m"] - distance_m), 1.0)
        self.assertLess(abs(with_gps["x_m"] - distance_m), 0.4)
        self.assertAlmostEqual(with_gps["y_m"], 0.0, delta=0.01)

    def test_gps_rejects_repeated_and_stale_fixes(self):
        gps = GpsPosition()
        fix = {"timestamp_ns": 1, "latitude_deg": 0.0, "longitude_deg": 0.0,
               "horizontal_accuracy_m": 0.05}
        self.assertIsNone(gps.measurement(fix, 1, np.zeros(2)))
        fix.update(timestamp_ns=1_000_000_001, longitude_deg=math.degrees(5 / 6_378_137))
        xy, _ = gps.measurement(fix, fix["timestamp_ns"], np.array([5.0, 0.0]))
        np.testing.assert_allclose(xy, [5.0, 0.0], atol=1e-8)
        self.assertIsNone(gps.measurement(fix, 1_020_000_001, np.array([5.0, 0.0])))
        self.assertIsNone(gps.measurement({**fix, "timestamp_ns": 1_100_000_001},
                                          1_400_000_001, np.array([5.0, 0.0])))
        jump = {**fix, "timestamp_ns": 1_100_000_001, "longitude_deg": math.degrees(35 / 6_378_137)}
        self.assertIsNone(gps.measurement(jump, jump["timestamp_ns"], np.array([5.5, 0.0])))
        recovered = {**fix, "timestamp_ns": 1_200_000_001, "longitude_deg": math.degrees(6 / 6_378_137)}
        xy, _ = gps.measurement(recovered, recovered["timestamp_ns"], np.array([6.0, 0.0]))
        np.testing.assert_allclose(xy, [6.0, 0.0], atol=1e-8)

    def test_live_command_reads_fsds_and_writes_pose_without_stdin(self):
        output = StringIO()
        args = ["odometry_ekf.py", "--live", "--port", "41452", "--count", "2"]
        packet = sample(1)
        with (
            patch("sys.argv", args),
            patch("odometry_ekf.connect_fsds") as connect,
            patch("odometry_ekf.configured_gps", return_value="Gps"),
            patch("odometry_ekf.live_readings") as readings,
            redirect_stdout(output),
        ):
            readings.return_value = iter([packet, sample(20_000_001)])
            main()

        connect.assert_called_once_with("127.0.0.1", 41452)
        readings.assert_called_once_with(connect.return_value, "FSCar", "", 40, 2, "Gps")
        self.assertEqual([json.loads(line)["timestamp_ns"] for line in output.getvalue().splitlines()],
                         [1, 20_000_001])

    def test_text_mode_labels_pose_and_converts_radians_to_degrees(self):
        args = [
            "odometry_ekf.py", "--live", "--count", "1", "--format", "text",
            "--wheel-radius", "0.18", "--wheelbase", "1.6",
        ]
        output = StringIO()
        with (
            patch("sys.argv", args),
            patch("odometry_ekf.connect_fsds"),
            patch("odometry_ekf.configured_gps", return_value=None),
            patch("odometry_ekf.live_readings", return_value=iter([sample(1, speed=3.0, yaw_rate=0.4)])),
            redirect_stdout(output),
        ):
            main()

        text = output.getvalue()
        self.assertIn("Position since start   X 0.00 m   Y 0.00 m", text)
        self.assertIn("Heading since start    0.0 deg", text)
        self.assertIn("Forward speed          3.00 m/s", text)
        self.assertIn("Yaw rate               22.9 deg/s", text)
        self.assertNotIn("\033", text)
