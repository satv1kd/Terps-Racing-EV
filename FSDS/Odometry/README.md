# FSDS sensor readout and odometry

This folder contains the standalone wheel-speed, steering, and IMU readout
and the planar odometry EKF. Run the commands from `FSDS/Odometry`.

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

The supplied simulator settings enable the IMU. Both live commands connect to
`127.0.0.1:41451` by default. Add `--port 41452` if the simulator is using that
port. On Windows you can also run Python through
`conda run --no-capture-output -n <environment>` to load the environment's DLLs.

## Live sensor readout

```sh
python sensor_readout.py --format text --hz 5
```

The readout shows wheel RPM, steering angles in degrees, and IMU data. Use
`--format json` for raw readings with steering angles in radians and separate
wheel-state and IMU timestamps. Press Ctrl+C to stop.

## Live odometry dashboard

Start parked on a flat track so the starting pose is well defined.

```sh
python odometry_ekf.py --live --format text
```

The dashboard shows start-relative X/Y, heading, forward speed, and yaw rate.
The EKF uses wheel RPM, front steering, gyro Z, and accelerometer X/Y. Its
default wheel radius and wheelbase are effective fits for the Technion car.
Override them with `--wheel-radius` and `--wheelbase`, in meters, for a different
vehicle. Expect position drift on longer drives and during sustained slip.

## Record and replay

```powershell
python sensor_readout.py --format json --hz 40 > drive.jsonl
python odometry_ekf.py drive.jsonl > pose.jsonl
```

Press Ctrl+C after recording and before replaying. The EKF's default JSON
output uses meters, seconds, and radians.

Run the tests with `python -m unittest discover -s tests -v`.
