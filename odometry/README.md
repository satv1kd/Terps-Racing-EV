# FSDS sensor readout and odometry

This folder contains two standalone tools. [The sensor readout](sensor_readout.py)
prints or records simulated wheel speed, steering angles, IMU readings, and GPS fixes.
[The odometry EKF](odometry_ekf.py) uses those readings to estimate how far the
car has moved and turned since the run started. Run the commands from
`odometry/` at the repository root.

## Available sensors

The supplied settings select the Technion car and enable one simulated IMU and GPS.
Wheel speed and steering come from the vehicle's built-in wheel-state packet.

| Source | Data available | Used by the odometry EKF |
| --- | --- | --- |
| Wheel speed | RPM for each of the four wheels | Combines the four readings into one forward-speed observation |
| Steering | Road-wheel angle for each wheel, in radians in JSON and degrees on screen | Uses the two front angles to estimate how sharply the car is turning |
| IMU gyroscope | Angular velocity on X, Y, and Z in rad/s | Uses Z to measure yaw rate |
| IMU accelerometer | Acceleration on X, Y, and Z in m/s² | Uses forward X and lateral Y on flat tracks |
| IMU orientation | Quaternion in X/Y/Z/W order provided by the simulator | Included in the raw readout |
| GPS | Timestamped latitude, longitude, and estimated horizontal accuracy | Corrects local X/Y drift once the GPS and odometry frames are aligned |
| LiDAR, cameras, and ground-speed sensor | LiDAR point clouds, RGB/depth images, and vehicle ground velocity | Available separately in FSDS, outside this readout's configuration |

FSDS models the IMU on an MPU-6000. At rest on level ground, its raw Z
acceleration is typically near −9.8 m/s² because the reading includes gravity.
Wheel RPM can overstate forward movement when the tires spin, so the EKF
checks wheel speed against the motion it predicts from the other readings.
[FSDS sensor API](https://fs-driverless.github.io/Formula-Student-Driverless-Simulator/v2.2.0/getting-started-with-python/) ·
[FSDS IMU model](https://fs-driverless.github.io/Formula-Student-Driverless-Simulator/v2.2.0/imu/) ·
[FSDS wheel-state release notes](https://github.com/FS-Driverless/Formula-Student-Driverless-Simulator/releases/tag/v2.2.0)

## Setup

Use Python 3.14 and install the dependencies in your environment.

```sh
python -m pip install -r requirements.txt
```

Get the [FSDS v2.2.0 simulator and client source](https://github.com/FS-Driverless/Formula-Student-Driverless-Simulator/releases/tag/v2.2.0).
Set `FSDS_LIB_PATH` to the simulator source checkout's `python` directory.
On Windows, activate your Python environment before running the scripts.

```powershell
$env:FSDS_LIB_PATH = 'C:\path\to\Formula-Student-Driverless-Simulator\python'
& 'C:\path\to\FSDS.exe' /Game/TrainingMap -windowed -ResX=1280 -ResY=720 -settings "$PWD\fsds-sensor-settings.json"
```

The supplied simulator settings enable the IMU and GPS. Both live commands connect to
`127.0.0.1:41451` by default. Add `--port 41452` if the simulator is using that
port. On Windows you can also run Python through
`conda run --no-capture-output -n <environment>` to load the environment's DLLs.

## Live sensor readout

```sh
python sensor_readout.py --format text --hz 5
```

The wheel labels are FL (front left), FR (front right), RL (rear left), and
RR (rear right). The wheel and IMU packets each have their own simulator
timestamp in nanoseconds. GPS has its own timestamp when enabled. Use
`--format json` to keep those timestamps with the raw readings. Press Ctrl+C
to stop.

## Live odometry dashboard

Start parked on a flat track so the starting pose is well defined.

```sh
python odometry_ekf.py --live --format text
```

The dashboard shows X/Y in meters, heading in degrees, forward speed in m/s,
and yaw rate in degrees per second. Each run starts at X = 0, Y = 0, with
heading zero facing the car's starting direction. Positive heading is a left
turn. The EKF estimates a local trajectory, so position errors can accumulate
on longer drives and during sustained slip.

The default wheel radius and wheelbase are effective fits for the Technion car.
Override them with `--wheel-radius` and `--wheelbase`, in meters, for a different
vehicle.

GPS is used automatically when present. Start parked and drive several meters
so the filter can align GPS movement with its start-relative frame. Older
recordings and simulator settings without GPS still work. Use `--no-gps` for
the wheel, steering, and IMU baseline. FSDS GPS accuracy is simulated and should
not be used to predict real-car performance.

## Record and replay

```powershell
python sensor_readout.py --format json --hz 40 > drive.jsonl
python odometry_ekf.py drive.jsonl > pose.jsonl
python odometry_ekf.py drive.jsonl --no-gps > pose-without-gps.jsonl
```

Press Ctrl+C after recording and before replaying. Each pose JSON line includes
`timestamp_ns`, `x_m`, `y_m`, `yaw_rad`, `speed_m_s`, and `yaw_rate_rad_s`.

Run the tests with `python -m unittest discover -s tests -v`.
