import argparse
import os
import select
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path

import numpy as np
import yaml

from cone_observation_model import ConeObservationModel
from odometry_model import OdometryModel
from pose2d import Pose2D
from run_recording import ConeScan, RunFrame, write_frame, write_header
from slam_run import SLAMRun, run_timestamp


def load_fsds():
    if path := os.environ.get('FSDS_LIB_PATH'):
        client_directory = Path(path).expanduser().resolve()
        if not (client_directory / 'fsds' / '__init__.py').is_file():
            raise SystemExit(
                f'FSDS_LIB_PATH must point to the FSDS checkout\'s python directory '
                f'(containing fsds/__init__.py). Got: {client_directory}'
            )
        sys.path.insert(0, str(client_directory))

    try:
        import fsds
    except ModuleNotFoundError as exc:
        if exc.name != 'fsds':
            raise
        raise SystemExit('FSDS client unavailable. Set FSDS_LIB_PATH to the FSDS checkout\'s python directory.') from None

    return fsds


def quaternion_to_yaw_rad(quaternion):
    x = quaternion.x_val
    y = quaternion.y_val
    z = quaternion.z_val
    w = quaternion.w_val

    norm = np.sqrt(x * x + y * y + z * z + w * w)
    x /= norm
    y /= norm
    z /= norm
    w /= norm

    sin_yaw = 2 * (w * z + x * y)
    cos_yaw = 1 - 2 * (y * y + z * z)

    return np.arctan2(sin_yaw, cos_yaw)

def ground_truth_pose(kinematics) -> Pose2D:
    return Pose2D(
        kinematics.position.x_val,
        kinematics.position.y_val,
        quaternion_to_yaw_rad(kinematics.orientation),
    )


def world_twist(kinematics) -> tuple[float, float, float]:
    return kinematics.linear_velocity.x_val, kinematics.linear_velocity.y_val, kinematics.angular_velocity.z_val


def fresh_car_state(client):
    # getCarState caches its last frame, which may still predate reset.
    first_timestamp = int(client.getCarState().timestamp)
    deadline = time.perf_counter() + 1.0
    while True:
        state = client.getCarState()
        if int(state.timestamp) > first_timestamp:
            return state
        if time.perf_counter() >= deadline:
            raise TimeoutError('FSDS did not publish a fresh car state after reset')
        time.sleep(0.001)


def main(record_path: Path | None = None, reset_requested: Callable[[], bool] | None = None):
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    client = load_fsds().FSDSClient()
    recording_started = False
    reset = False

    with suppress(KeyboardInterrupt), ExitStack() as on_exit:
        recording = None
        if record_path is not None:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            recording = on_exit.enter_context(record_path.open('x', encoding='utf-8', buffering=1))

        run = SLAMRun(config, on_exit, Path('logs'), run_timestamp())

        def process(frame):
            if recording is not None:
                write_frame(recording, frame)
            run.process(frame)

        client.reset()
        referee = client.getRefereeState()

        odometry_model = OdometryModel(config=config['odometry'])
        cone_observation_model = ConeObservationModel(
            referee.cones,
            referee.initial_position.x,
            referee.initial_position.y,
            config=config['cone_observation'],
        )

        initial_state = fresh_car_state(client)
        initial_kinematics = initial_state.kinematics_estimated
        initial_truth = ground_truth_pose(initial_kinematics)
        if recording is not None:
            write_header(recording, config, cone_observation_model.cones)
        on_exit.callback(run.write_map, cone_observation_model.cones)

        start_time = time.perf_counter()
        initial_scan = ConeScan(
            cone_observation_model.observe(initial_truth),
            cone_observation_model.last_observation_cone_indices,
            odometry_model.get_pose(),
        )

        previous_sim_timestamp = int(initial_state.timestamp)
        process(RunFrame(previous_sim_timestamp, 0.0, initial_truth, None, initial_scan))
        if record_path is not None:
            recording_started = True
            print(f'FSDS recording: {record_path.resolve()}', flush=True)
            print('Drive in FSDS now.', flush=True)
            if reset_requested is not None:
                print('Return here and press Enter to save and reset, or Ctrl+C to save and stop.', flush=True)
            else:
                print('Return here and press Ctrl+C to save.', flush=True)
        previous_heading = initial_truth.theta
        previous_twist = world_twist(initial_kinematics)
        odometry_period = 1.0 / config['odometry']['rate_hz']
        observation_period = 1.0 / config['cone_observation']['rate_hz']
        next_odometry_measurement_time = start_time + odometry_period
        next_cone_observation_time = start_time + observation_period

        while reset_requested is None or not reset_requested():
            state = client.getCarState()
            current_time = time.perf_counter()
            odometry_due = current_time >= next_odometry_measurement_time
            observation_due = current_time >= next_cone_observation_time
            if not (odometry_due or observation_due):
                continue
            sim_timestamp = int(state.timestamp)
            if sim_timestamp < previous_sim_timestamp:
                raise RuntimeError('FSDS car-state timestamps moved backwards during SLAM')
            if sim_timestamp == previous_sim_timestamp:
                continue

            kinematics = state.kinematics_estimated
            current_truth = ground_truth_pose(kinematics)
            twist = world_twist(kinematics)
            dt = (sim_timestamp - previous_sim_timestamp) / 1e9
            # Integrate to this frame even when only the cone scan is due.
            pose_delta = odometry_model.update_from_world_twists(previous_twist, twist, previous_heading, dt)
            previous_sim_timestamp = sim_timestamp
            previous_heading = current_truth.theta
            previous_twist = twist
            next_odometry_measurement_time = current_time + odometry_period

            scan = None
            if observation_due:
                scan = ConeScan(
                    cone_observation_model.observe(current_truth),
                    cone_observation_model.last_observation_cone_indices,
                    odometry_model.get_pose(),
                )
                next_cone_observation_time = current_time + observation_period
            process(RunFrame(sim_timestamp, current_time - start_time, current_truth, pose_delta, scan))
        reset = True

    if recording_started:
        print(f'Recording saved to {record_path.resolve()}')
    if reset:
        client.reset()
        print('Car reset. Recording stopped.')


def terminal_reset_requested() -> bool:
    if os.name == 'nt':
        import msvcrt

        reset = False
        while msvcrt.kbhit():
            if msvcrt.getwch() == '\r':
                reset = True
        return reset

    readable, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(readable) and b'\n' in os.read(sys.stdin.fileno(), 4096)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run cone SLAM against the local FSDS simulator.')
    parser.add_argument(
        '--record', nargs='?', const=True, type=Path, metavar='FILE',
        help='record to a timestamped file in recordings/ or to the given file',
    )
    args = parser.parse_args()
    try:
        if args.record is True:
            path = Path('recordings') / f'fsds-run-{run_timestamp()}.jsonl'
            main(path, reset_requested=terminal_reset_requested if sys.stdin.isatty() else None)
        else:
            main(record_path=args.record)
    except FileExistsError as exc:
        parser.exit(1, f'Output file already exists: {exc.filename}\n')
