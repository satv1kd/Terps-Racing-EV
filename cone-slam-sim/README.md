# Cone SLAM simulator

This project uses odometry and cone observations from the Formula Student
Driverless Simulator (FSDS) to estimate the car's pose and build a cone map.
Run the commands below from the `cone-slam-sim` directory.

## Install with Python 3.14

On macOS or glibc-based Linux (x86-64 or ARM64), use a standard CPython 3.14
installation. [GTSAM wheel availability](https://pypi.org/project/gtsam/4.3.0/#files)

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows x64, use PowerShell with Conda available. Install GTSAM from
conda-forge because its PyPI release has no Windows wheel. The requirements
file installs the remaining Python dependencies.
[GTSAM conda-forge builds](https://anaconda.org/conda-forge/gtsam/files)

```powershell
conda create --name cone-slam --override-channels --channel conda-forge python=3.14 gtsam=4.3.0 numpy=2.5.5 pip
conda activate cone-slam
python -m pip install -r requirements.txt
```

Run the [test suite](tests/) with `python -m unittest discover -v`. It runs
without an FSDS checkout or a running simulator.

## Run with FSDS

Get the simulator and the matching Python client source from
[FSDS v2.2.0](https://github.com/FS-Driverless/Formula-Student-Driverless-Simulator/releases/tag/v2.2.0).
The project manifest supplies the client's RPC dependencies for Python 3.14.
Use it in place of the FSDS checkout's legacy Python requirements file.

Start the simulator locally. Set `FSDS_LIB_PATH` to the checkout's `python`
directory, which contains `fsds/__init__.py`. If you already have the correct
`fsds` client on Python's import path, you can leave the variable unset.

macOS or Linux shell

```sh
export FSDS_LIB_PATH="/path/to/Formula-Student-Driverless-Simulator/python"
python main.py
```

Windows PowerShell

```powershell
$env:FSDS_LIB_PATH = 'C:\Projects\Formula-Student-Driverless-Simulator\python'
python main.py
```

The script resets the simulator car at startup. Drive the car in FSDS while the
script runs. Press Ctrl+C to stop and write the final cone-map report. The pose,
association, and cone-map CSVs are saved under `logs/`.

## Inspect live wheel, steering, and IMU data

Use the supplied [sensor settings](fsds-sensor-settings.json) to enable the IMU.
From the cone-SLAM directory in PowerShell, launch the Training Map with your
path to the FSDS executable.

```powershell
& 'C:\path\to\FSDS.exe' /Game/TrainingMap -windowed -ResX=1280 -ResY=720 -settings "$PWD\fsds-sensor-settings.json"
```

In the Python environment above, with `FSDS_LIB_PATH` set, run the readout in
a second terminal. It connects to localhost on port 41451 by default.

```sh
python sensor_readout.py --format text --hz 5
```

The display shows wheel RPM, steering angle in degrees, and the IMU gyroscope,
accelerometer, and orientation quaternion. Pass `--format json` to emit JSON
lines with steering in radians and separate wheel-state and IMU timestamps.
Press Ctrl+C to stop.

## Estimate planar odometry with the EKF

Start parked on a flat track. With the Python environment activated and
`FSDS_LIB_PATH` set as above, run the EKF against the running simulator.
Add `--port 41452` if the simulator is running on that port.

```powershell
python odometry_ekf.py --live --format text
```

The terminal view refreshes at up to 5 Hz while the filter processes each
fresh sample. It displays start-relative X/Y in meters, heading in degrees,
forward speed in m/s, and yaw rate in degrees per second. The default JSON
output uses radians and keeps the sensor timestamps. On Windows, use the
activated Conda environment or run the command through
`conda run --no-capture-output -n cone-slam` so Python can load its native DLLs.

To capture the raw sensors for a later replay, run the following. Press Ctrl+C
to finish the recording before replaying it.

```powershell
python sensor_readout.py --format json --hz 40 > drive.jsonl
python odometry_ekf.py drive.jsonl > pose.jsonl
```

Each pose row gives start-relative position, yaw, forward speed, and yaw rate.
An advancing packet from either stream can update the filter. It uses wheel RPM,
front steering, gyro Z, and accelerometer X and Y. The defaults are effective
fits from the Technion model on the FSDS Training Map. For other vehicles,
specify `--wheel-radius` and `--wheelbase` in meters. Expect drift on longer runs
and in sustained wheel slip.

## Record on Windows and replay on Mac

Open a track in FSDS. With `FSDS_LIB_PATH` set, run this from the `cone-slam-sim`
directory in PowerShell.

```powershell
python main.py --hotkeys
```

Wait for `Ready`, then keep FSDS focused. Press **F9** at the starting line to
start recording from the current position. Press **F9** again to save the run
and return to `Ready`. Press **F7** to reset the car. If you were recording,
F7 also discards that attempt. Each action has its own tone, and saving prints
the file path, duration, and cone scan count. Press Ctrl+C in the terminal to
quit. If a capture is active, Ctrl+C saves it, and the recorder finishes any
pending scores before exiting.

Hotkey mode saves replay-ready files under `recordings/` and scores each saved
drive in the background using the recorded settings. You can start another run
while it replays. The terminal prints SLAM and odometry position and heading
RMSE against ground truth, plus the path to `summary.csv`. The summary and
detailed reports are saved under `logs/batch_<timestamp>/`. For a recording
with only the initial scan, the terminal explains why pose errors are unavailable.

For a single recording with live SLAM reports, use the terminal controls.

```powershell
python main.py --record
```

Wait for `Drive in FSDS now`, then switch to the simulator and drive. When
you finish, return to PowerShell and press Ctrl+C. The recorder prints the
full path to the saved file. Each run gets a timestamped filename under
`recordings/`.

To reset the car, return to PowerShell and press Enter. This saves the current
recording, resets the car, and returns you to the prompt. Run
`python main.py --record` when you want to record another attempt.

To record a single run with a specific filename, pass
`--record recordings/fsds-run-001.jsonl`.

The JSON Lines file contains the odometry deltas and simulated cone detections
in estimator order, along with simulator timestamps and ground truth. The
runner reads `config.yaml` at startup and saves those settings in the recording.
If you want to transfer a short run through GitHub, commit and push the
recording from Windows, then pull the same branch on your Mac.
You can also copy the file directly.

In the Python 3.14 environment on your Mac, run the following with the path
to the recording you copied.

```sh
python replay.py recordings/fsds-run-001.jsonl
```

Replay uses the recorded measurements and configuration. It runs without FSDS
and writes new CSVs under `logs/` with `replay` in their names. The accuracy CSV
compares SLAM and odometry against ground truth. The cone map CSV lists matches,
missed cones, and unmatched estimates. To compare estimator settings on the
same measurements, pass `--config config.yaml`. Use `--output-dir` to direct
the CSVs to a separate folder.

## Compare a batch of recordings

See the [recording index](recordings/README.md) for the included drives.

Replay all `.jsonl` files directly under `recordings/`, or pass individual
recording paths to choose a subset.

```sh
python batch_replay.py recordings/
```

Open `logs/batch_<timestamp>/summary.csv` for one row per recording. The pose
comparison reports SLAM and odometry position and heading RMSE over the same
cone scans, excluding the starting pose. A positive reduction means SLAM had
lower error. The summary also includes cone map RMSE, missed cones, unmatched
landmarks, and matched and deferred revisit detections. A revisit mismatch is
an accepted revisit whose truth cone ID differs from the one that created the
matched landmark.

Each drive's detailed CSVs are in its own folder beside the summary. The batch
continues after a failed replay, records the error in the summary, and exits
with a nonzero status if any recording failed. Recordings with only the
starting scan have blank pose errors. Use `--config config.yaml` to test one
configuration across the batch or `--output-dir PATH` to choose a report
location. By default, each replay uses the configuration saved in its recording.
