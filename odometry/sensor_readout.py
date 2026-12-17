"""Read FSDS wheel speed, steering angles, IMU data, and GPS fixes."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time


WHEELS = ("fl", "fr", "rl", "rr")


def components(vector, axes):
    return {axis: getattr(vector, f"{axis}_val") for axis in axes}


def format_values(values, decimals):
    return "   ".join(f"{name.upper()} {value:.{decimals}f}" for name, value in values.items())


def format_text(reading):
    wheel_speed = format_values(reading["wheel_speed_rpm"], 2)
    steering = format_values(
        {wheel: math.degrees(radians) for wheel, radians in reading["steering_angle_rad"].items()},
        2,
    )
    imu = reading["imu"]
    gyro = format_values(imu["angular_velocity_rad_s"], 4)
    accel = format_values(imu["linear_acceleration_m_s2"], 3)
    orientation = format_values(imu["orientation_xyzw"], 4)
    lines = [
        "FSDS sensor readout   |   Ctrl+C to stop",
        "",
        f"Wheel-state sensors | {reading['wheel_state_timestamp_ns']} ns",
        f"  Wheel speed (RPM)     {wheel_speed}",
        f"  Steering angle (deg)  {steering}",
        "",
        f"IMU | {imu['timestamp_ns']} ns",
        f"  Gyroscope (rad/s)     {gyro}",
        f"  Accelerometer (m/s^2) {accel}",
        f"  Orientation (x/y/z/w) {orientation}",
    ]
    if gps := reading.get("gps"):
        lines.extend([
            "",
            f"GPS | {gps['timestamp_ns']} ns",
            f"  Latitude {gps['latitude_deg']:.7f} deg   Longitude {gps['longitude_deg']:.7f} deg",
            f"  Horizontal accuracy {gps['horizontal_accuracy_m']:.2f} m",
        ])
    return "\n".join([*lines, "", "FL front-left   FR front-right   RL rear-left   RR rear-right"])


def configured_gps(client, vehicle):
    settings = json.loads(client.getSettingsString())
    sensors = settings.get("Vehicles", {}).get(vehicle, {}).get("Sensors", {})
    return next(
        (name for name, sensor in sensors.items()
         if sensor.get("SensorType") == 3 and sensor.get("Enabled", True)),
        None,
    )


def live_readings(client, vehicle, imu_name, rate_hz, count, gps_name=None):
    period = 1 / rate_hz
    emitted = 0
    while count is None or emitted < count:
        start = time.monotonic()
        # The FSDS Python wrapper has no wheel method, but the server exposes this RPC.
        wheels = client.client.call("simGetWheelStates", vehicle)
        imu = client.getImuData(imu_name, vehicle)
        reading = {
            "wheel_state_timestamp_ns": wheels["time_stamp"],
            "wheel_speed_rpm": {wheel: wheels[f"{wheel}_rpm"] for wheel in WHEELS},
            "steering_angle_rad": {
                wheel: wheels[f"{wheel}_steering_angle"] for wheel in WHEELS
            },
            "imu": {
                "timestamp_ns": imu.time_stamp,
                "angular_velocity_rad_s": components(imu.angular_velocity, "xyz"),
                "linear_acceleration_m_s2": components(imu.linear_acceleration, "xyz"),
                "orientation_xyzw": components(imu.orientation, "xyzw"),
            },
        }
        if gps_name is not None:
            gps = client.getGpsData(gps_name, vehicle)
            point = gps.gnss.geo_point
            reading["gps"] = {
                "timestamp_ns": gps.time_stamp,
                "latitude_deg": point.latitude,
                "longitude_deg": point.longitude,
                "horizontal_accuracy_m": gps.gnss.eph,
            }
        yield reading
        emitted += 1
        remaining = period - (time.monotonic() - start)
        if remaining > 0 and (count is None or emitted < count):
            time.sleep(remaining)


def stream_readings(client, vehicle, imu_name, rate_hz, count, output, output_format="json", gps_name=None):
    refresh_screen = output_format == "text" and count is None and output.isatty()
    for reading in live_readings(client, vehicle, imu_name, rate_hz, count, gps_name):
        if output_format == "text":
            prefix = "\033[H\033[J" if refresh_screen else ""
            print(prefix + format_text(reading), file=output, flush=True)
        else:
            print(json.dumps(reading, allow_nan=False), file=output, flush=True)


def connect_fsds(host, port):
    if library_path := os.environ.get("FSDS_LIB_PATH"):
        library = Path(library_path)
        if not (library / "fsds" / "__init__.py").is_file():
            raise ImportError("FSDS_LIB_PATH must point to the simulator checkout's python directory.")
        sys.path.insert(0, str(library))
    from fsds import FSDSClient

    return FSDSClient(ip=host, port=port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="FSDS host (default: localhost)")
    parser.add_argument("--port", type=int, default=41451, help="FSDS RPC port (default: 41451)")
    parser.add_argument("--vehicle", default="FSCar", help="Vehicle name (default: FSCar)")
    parser.add_argument("--imu", default="", help="IMU name (default: the sole configured IMU)")
    parser.add_argument("--hz", type=float, default=10, help="Maximum readout rate (default: 10 Hz)")
    parser.add_argument("--count", type=int, help="Number of rows to print (default: until Ctrl+C)")
    parser.add_argument("--format", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args()
    if not math.isfinite(args.hz) or args.hz <= 0:
        parser.error("--hz must be finite and positive")
    if args.count is not None and args.count <= 0:
        parser.error("--count must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    try:
        client = connect_fsds(args.host, args.port)
        stream_readings(client, args.vehicle, args.imu, args.hz, args.count, sys.stdout, args.format,
                        configured_gps(client, args.vehicle))
    except KeyboardInterrupt:
        return
    except Exception as error:
        parser.exit(1, f"FSDS sensor read failed at {args.host}:{args.port}: {error}\n")


if __name__ == "__main__":
    main()
