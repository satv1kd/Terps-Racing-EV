"""Estimate start-relative planar odometry from FSDS sensor-readout JSON lines."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from sensor_readout import WHEELS, configured_gps, connect_fsds, live_readings


class GpsPosition:
    """Convert fresh FSDS fixes into the odometry frame without using simulator yaw."""

    def __init__(self):
        self.timestamp_ns = 0
        self.origin = None
        self.anchor_xy = None
        self.rotation = None
        self.last_displacement = np.zeros(2)

    def measurement(self, fix, timestamp_ns, odom_xy):
        gps_stamp = fix.get("timestamp_ns")
        latitude = fix.get("latitude_deg")
        longitude = fix.get("longitude_deg")
        accuracy = fix.get("horizontal_accuracy_m")
        if type(gps_stamp) is not int or gps_stamp <= self.timestamp_ns:
            return None
        if abs(timestamp_ns - gps_stamp) > 150_000_000:
            return None
        if not all(type(value) in (int, float) and math.isfinite(value)
                   for value in (latitude, longitude, accuracy)):
            return None
        if not (-90 < latitude < 90 and -180 <= longitude <= 180 and 0 < accuracy <= 10):
            return None
        latitude, longitude = math.radians(latitude), math.radians(longitude)
        if self.origin is None:
            self.timestamp_ns = gps_stamp
            self.origin = (latitude, longitude)
            self.anchor_xy = odom_xy.copy()
            return None

        lat0, lon0 = self.origin
        # FSDS derives GPS by interpreting simulator X/Y as east/north. Use the
        # WGS84 local tangent approximation, suitable for a short race track.
        eccentricity_sq = 6.69437999014e-3
        scale = math.sqrt(1 - eccentricity_sq * math.sin(lat0) ** 2)
        north = (latitude - lat0) * 6_378_137 * (1 - eccentricity_sq) / scale ** 3
        east = math.remainder(longitude - lon0, math.tau) * 6_378_137 * math.cos(lat0) / scale
        displacement = np.array([east, north])
        # Check successive fixes against one another rather than against a pose
        # that may already have drifted during wheelspin or hard braking.
        dt = (gps_stamp - self.timestamp_ns) / 1e9
        if np.linalg.norm(displacement - self.last_displacement) > 35 * dt + max(0.75, 4 * accuracy):
            return None
        self.last_displacement = displacement
        self.timestamp_ns = gps_stamp
        if self.rotation is None:
            odom_displacement = odom_xy - self.anchor_xy
            min_baseline = max(4.0, 8 * accuracy)
            if math.hypot(north, east) < min_baseline or np.linalg.norm(odom_displacement) < 2.0:
                return None
            heading = math.atan2(odom_displacement[1], odom_displacement[0]) - math.atan2(north, east)
            c, s = math.cos(heading), math.sin(heading)
            self.rotation = np.array([[c, -s], [s, c]])
        return self.anchor_xy + self.rotation @ displacement, max(0.25, accuracy)


class PlanarEKF:
    """State is x, y, yaw, forward speed, and yaw rate in SI units."""

    def __init__(self, wheel_radius_m=0.210, wheelbase_m=1.31, use_gps=True):
        if any(not math.isfinite(value) or value <= 0 for value in (wheel_radius_m, wheelbase_m)):
            raise ValueError("wheel radius and wheelbase must be finite and positive")
        self.wheel_radius_m = wheel_radius_m
        self.wheelbase_m = wheelbase_m
        self.state = np.zeros(5)
        self.covariance = np.diag(np.square([0.0, 0.0, 0.0, 0.5, 0.10]))
        self.wheel_stamp = self.imu_stamp = None
        self.acceleration = 0.0
        self.gps = GpsPosition() if use_gps else None

    def predict(self, dt):
        _, _, yaw, speed, yaw_rate = self.state
        heading = yaw + yaw_rate * dt / 2
        distance = (speed + self.acceleration * dt / 2) * dt
        cos_heading, sin_heading = math.cos(heading), math.sin(heading)
        yaw_derivative = np.array([-distance * sin_heading, distance * cos_heading])
        transition = np.eye(5)
        transition[:2, 2] = yaw_derivative
        transition[:2, 3] = dt * np.array([cos_heading, sin_heading])
        transition[:2, 4] = yaw_derivative * dt / 2
        transition[2, 4] = dt
        # Process noise accounts for acceleration and yaw-rate changes within a sample.
        noise_input = np.array([
            [cos_heading * dt / 2, 0],
            [sin_heading * dt / 2, 0],
            [0, dt / 2],
            [1, 0],
            [0, 1],
        ])
        process_noise = dt * noise_input @ np.diag([1.2 ** 2, 0.8 ** 2]) @ noise_input.T
        self.covariance = transition @ self.covariance @ transition.T + process_noise
        self.state += [distance * cos_heading, distance * sin_heading, yaw_rate * dt,
                       self.acceleration * dt, 0.0]

    def correct(self, residual, jacobian, sigma, gate=math.inf):
        variance = sigma ** 2
        cross_covariance = self.covariance @ jacobian
        innovation_variance = jacobian @ cross_covariance + variance
        if abs(residual) > gate * math.sqrt(innovation_variance):
            return
        gain = cross_covariance / innovation_variance
        self.state += gain * residual
        # Joseph form preserves covariance symmetry and positive semidefiniteness.
        correction = np.eye(5) - np.outer(gain, jacobian)
        self.covariance = (
            correction @ self.covariance @ correction.T + variance * np.outer(gain, gain)
        )

    def update(self, reading):
        wheel_stamp = reading["wheel_state_timestamp_ns"]
        imu = reading["imu"]
        imu_stamp = imu["timestamp_ns"]
        if any(type(stamp) is not int or stamp <= 0 for stamp in (wheel_stamp, imu_stamp)):
            raise ValueError("sensor timestamps must be positive integer nanoseconds")
        stamp = max(wheel_stamp, imu_stamp)
        wheel_fresh, imu_fresh = wheel_stamp != self.wheel_stamp, imu_stamp != self.imu_stamp
        if self.wheel_stamp is not None:
            if wheel_stamp < self.wheel_stamp or imu_stamp < self.imu_stamp:
                raise ValueError("sensor timestamps moved backward; start a new recording after a reset")
            if not (wheel_fresh or imu_fresh):
                return None
            dt = (stamp - max(self.wheel_stamp, self.imu_stamp)) / 1e9
            if dt > 0.5:
                raise ValueError("sensor gap exceeds 0.5 seconds")
        if abs(wheel_stamp - imu_stamp) > 100_000_000:
            raise ValueError("wheel and IMU timestamps differ by more than 100 ms")

        acceleration = imu["linear_acceleration_m_s2"]["x"]
        lateral = imu["linear_acceleration_m_s2"]["y"]
        gyro = imu["angular_velocity_rad_s"]["z"]
        rpm = reading["wheel_speed_rpm"]
        steering = reading["steering_angle_rad"]
        values = (acceleration, lateral, gyro, *(rpm[w] for w in WHEELS), steering["fl"], steering["fr"])
        if not all(math.isfinite(value) for value in values):
            raise ValueError("sensor values used by the filter must be finite")
        wheel_speed = self.wheel_radius_m * math.tau / 60 * np.mean([
            rpm[w] * math.cos(steering[w]) if w[0] == "f" else rpm[w] for w in WHEELS
        ])
        # Positive steering from FSDS is a right turn. Positive yaw is left.
        curvature = -math.tan((steering["fl"] + steering["fr"]) / 2) / self.wheelbase_m

        if self.wheel_stamp is None:
            self.state[3:] = (wheel_speed, gyro)
        else:
            self.predict(dt)
        if imu_fresh:
            self.correct(gyro - self.state[4], np.array([0, 0, 0, 0, 1]), 0.035)
        if wheel_fresh:
            # Treat the four smoothed, correlated RPMs as one speed observation.
            wheel_sigma = 0.45 + 0.05 * abs(self.state[3])
            self.correct(wheel_speed - self.state[3], np.array([0, 0, 0, 1, 0]), wheel_sigma, gate=4.0)
            self.correct(curvature * self.state[3] - self.state[4],
                         np.array([0, 0, 0, -curvature, 1]), 0.35, gate=4.0)
        if imu_fresh:
            speed, yaw_rate = self.state[3:]
            self.correct(lateral - speed * yaw_rate, np.array([0, 0, 0, yaw_rate, speed]), 2.0, gate=4.0)
            self.acceleration = acceleration
        if self.gps is not None and isinstance(fix := reading.get("gps"), dict):
            measurement = self.gps.measurement(fix, stamp, self.state[:2])
            if measurement is not None:
                position, sigma = measurement
                for axis in (0, 1):
                    jacobian = np.eye(5)[axis]
                    self.correct(position[axis] - self.state[axis], jacobian, sigma)
        self.state[2] = math.remainder(self.state[2], math.tau)
        self.wheel_stamp, self.imu_stamp = wheel_stamp, imu_stamp

        return {
            "timestamp_ns": stamp,
            **dict(zip(("x_m", "y_m", "yaw_rad", "speed_m_s", "yaw_rate_rad_s"), map(float, self.state))),
        }


def open_recording(path):
    with path.open("rb") as recording:
        bom = recording.read(2)
    encoding = "utf-16" if bom in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return path.open(encoding=encoding)


def format_pose(estimate):
    return "\n".join([
        "FSDS live odometry",
        "",
        f"Position since start   X {estimate['x_m']:z.2f} m   Y {estimate['y_m']:z.2f} m",
        f"Heading since start    {math.degrees(estimate['yaw_rad']):z.1f} deg",
        f"Forward speed          {estimate['speed_m_s']:z.2f} m/s",
        f"Yaw rate               {math.degrees(estimate['yaw_rate_rad_s']):z.1f} deg/s",
        "",
        "Positive heading and yaw rate mean left. Press Ctrl+C to stop.",
    ])


def write_estimates(estimator, readings, output_format, refresh_screen=False):
    next_refresh = 0.0
    for reading in readings:
        estimate = estimator.update(reading)
        if estimate is None:
            continue
        if output_format == "json":
            print(json.dumps(estimate, allow_nan=False), flush=True)
        elif not refresh_screen:
            print(format_pose(estimate), flush=True)
        else:
            now = time.monotonic()
            if now >= next_refresh:
                print("\033[H\033[J" + format_pose(estimate), flush=True)
                next_refresh = now + 0.2


def recording_readings(source):
    for line_number, line in enumerate(source, 1):
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError as error:
                raise ValueError(f"invalid JSON at input line {line_number}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=Path, help="Input file (default: standard input)")
    parser.add_argument("--live", action="store_true", help="Read directly from the running simulator")
    parser.add_argument("--host", default="127.0.0.1", help="FSDS host for live mode")
    parser.add_argument("--port", type=int, default=41451, help="FSDS RPC port for live mode")
    parser.add_argument("--vehicle", default="FSCar", help="Vehicle name for live mode")
    parser.add_argument("--imu", default="", help="IMU name for live mode")
    parser.add_argument("--hz", type=float, default=40, help="Maximum FSDS polling rate for live mode")
    parser.add_argument("--count", type=int, help="Stop live mode after reading this many packets")
    parser.add_argument("--format", choices=("json", "text"), default="json", help="Output format")
    parser.add_argument("--wheel-radius", type=float, default=0.210, help="Effective tire radius in meters")
    parser.add_argument("--wheelbase", type=float, default=1.31, help="Effective wheelbase in meters")
    parser.add_argument("--no-gps", action="store_true", help="Ignore GPS fixes for comparison")
    args = parser.parse_args()
    if args.live and args.recording:
        parser.error("choose either --live or a recording file")
    if not math.isfinite(args.hz) or args.hz <= 0:
        parser.error("--hz must be finite and positive")
    if args.count is not None and (args.count <= 0 or not args.live):
        parser.error("--count must be positive and used with --live")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        estimator = PlanarEKF(args.wheel_radius, args.wheelbase, use_gps=not args.no_gps)
        if args.live:
            client = connect_fsds(args.host, args.port)
            gps_name = None if args.no_gps else configured_gps(client, args.vehicle)
            packets = live_readings(client, args.vehicle, args.imu, args.hz, args.count, gps_name)
            refresh_screen = args.format == "text" and args.count is None and sys.stdout.isatty()
            write_estimates(estimator, packets, args.format, refresh_screen)
        else:
            with open_recording(args.recording) if args.recording else nullcontext(sys.stdin) as source:
                write_estimates(estimator, recording_readings(source), args.format)
    except KeyboardInterrupt:
        return
    except Exception as error:
        source_label = f" at {args.host}:{args.port}" if args.live else ""
        parser.exit(1, f"Odometry input error{source_label}: {error}\n")


if __name__ == "__main__":
    main()
