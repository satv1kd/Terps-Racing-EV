import json
import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

from sensor_readout import configured_gps, format_text, live_readings, stream_readings


class SensorReadoutTest(unittest.TestCase):
    def test_reads_enabled_gps_and_keeps_its_own_timestamp(self):
        client = Mock()
        client.getSettingsString.return_value = json.dumps({"Vehicles": {"FSCar": {"Sensors": {
            "Disabled": {"SensorType": 3, "Enabled": False},
            "Gps": {"SensorType": 3, "Enabled": True},
        }}}})
        client.client.call.return_value = {"time_stamp": 123, **{
            f"{wheel}_{field}": 0.0
            for wheel in ("fl", "fr", "rl", "rr") for field in ("rpm", "steering_angle")
        }}
        vector = SimpleNamespace(x_val=0.0, y_val=0.0, z_val=0.0, w_val=1.0)
        client.getImuData.return_value = SimpleNamespace(
            time_stamp=124, angular_velocity=vector, linear_acceleration=vector, orientation=vector,
        )
        client.getGpsData.return_value = SimpleNamespace(time_stamp=122, gnss=SimpleNamespace(
            geo_point=SimpleNamespace(latitude=47.0, longitude=-122.0), eph=0.04,
        ))

        gps_name = configured_gps(client, "FSCar")
        reading = next(live_readings(client, "FSCar", "Imu", 10, 1, gps_name))

        client.getGpsData.assert_called_once_with("Gps", "FSCar")
        self.assertEqual(reading["gps"], {
            "timestamp_ns": 122, "latitude_deg": 47.0, "longitude_deg": -122.0,
            "horizontal_accuracy_m": 0.04,
        })

    def test_labels_each_source_and_displays_human_readable_units(self):
        reading = {
            "wheel_state_timestamp_ns": 123,
            "wheel_speed_rpm": {"fl": 12.125, "fr": 13.0, "rl": 14.0, "rr": 15.0},
            "steering_angle_rad": {"fl": 0.1, "fr": -0.2, "rl": 0.0, "rr": 0.0},
            "imu": {
                "timestamp_ns": 124,
                "angular_velocity_rad_s": {"x": 0.01, "y": 0.02, "z": -0.03},
                "linear_acceleration_m_s2": {"x": 0.1, "y": 0.2, "z": -9.8},
                "orientation_xyzw": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            },
        }

        display = format_text(reading)

        self.assertIn("Wheel speed (RPM)     FL 12.12", display)
        self.assertIn("Steering angle (deg)  FL 5.73", display)
        self.assertIn("FR -11.46", display)
        self.assertIn("IMU | 124 ns", display)
        self.assertIn("Gyroscope (rad/s)", display)
        self.assertIn("Accelerometer (m/s^2)", display)
        self.assertIn("Orientation (x/y/z/w)", display)

    def test_prints_only_wheel_speed_steering_and_imu_with_native_timestamps(self):
        client = Mock()
        client.client.call.return_value = {
            "time_stamp": 9_000_000_000_000_001,
            "fl_rpm": 10.0,
            "fr_rpm": 11.0,
            "rl_rpm": 12.0,
            "rr_rpm": 13.0,
            "fl_steering_angle": -0.2,
            "fr_steering_angle": -0.3,
            "rl_steering_angle": 0.0,
            "rr_steering_angle": 0.0,
            "fl_rotation_angle": 2.0,
        }
        client.getImuData.return_value = SimpleNamespace(
            time_stamp=9_000_000_000_000_004,
            angular_velocity=SimpleNamespace(x_val=0.1, y_val=0.2, z_val=0.3),
            linear_acceleration=SimpleNamespace(x_val=1.0, y_val=2.0, z_val=9.8),
            orientation=SimpleNamespace(x_val=0.0, y_val=0.0, z_val=0.0, w_val=1.0),
        )
        output = StringIO()

        stream_readings(client, "FSCar", "Imu", 10, 1, output)

        client.client.call.assert_called_once_with("simGetWheelStates", "FSCar")
        client.getImuData.assert_called_once_with("Imu", "FSCar")
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        self.assertEqual(
            json.loads(output.getvalue()),
            {
                "wheel_state_timestamp_ns": 9_000_000_000_000_001,
                "wheel_speed_rpm": {"fl": 10.0, "fr": 11.0, "rl": 12.0, "rr": 13.0},
                "steering_angle_rad": {"fl": -0.2, "fr": -0.3, "rl": 0.0, "rr": 0.0},
                "imu": {
                    "timestamp_ns": 9_000_000_000_000_004,
                    "angular_velocity_rad_s": {"x": 0.1, "y": 0.2, "z": 0.3},
                    "linear_acceleration_m_s2": {"x": 1.0, "y": 2.0, "z": 9.8},
                    "orientation_xyzw": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                },
            },
        )
