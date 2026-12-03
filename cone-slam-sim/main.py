import csv
import math
import os
import sys
import time
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
import gtsam

from cone_map_report import write_cone_map_report
from cone_observation_model import ConeObservationModel
from odometry_model import OdometryModel
from pose2d import Pose2D
from graph_slam import ConeAssociation, GraphSLAM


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


def write_accuracy_sample(writer, elapsed_s: float, graph: GraphSLAM, truth: gtsam.Pose2, odometry: Pose2D) -> None:
    estimate = graph.get_pose_estimate()
    position_error = math.hypot(estimate.x() - truth.x(), estimate.y() - truth.y())
    yaw_error = abs(math.remainder(estimate.theta() - truth.theta(), math.tau))
    odometry_position_error = math.hypot(odometry.x - truth.x(), odometry.y - truth.y())
    odometry_yaw_error = abs(math.remainder(odometry.theta - truth.theta(), math.tau))
    writer.writerow([
        elapsed_s, graph.pose_index,
        truth.x(), truth.y(), math.degrees(truth.theta()),
        estimate.x(), estimate.y(), math.degrees(estimate.theta()),
        position_error, math.degrees(yaw_error),
        odometry.x, odometry.y, math.degrees(odometry.theta),
        odometry_position_error, math.degrees(odometry_yaw_error),
    ])


def write_associations(writer, elapsed_s: float, pose_index: int, associations: list[ConeAssociation],
                       truth_ids: list[int], landmark_origins: dict[int, int], correction: gtsam.Pose2) -> None:
    correction_m = math.hypot(correction.x(), correction.y())
    correction_yaw_deg = math.degrees(correction.theta())
    for association in associations:
        truth_id = truth_ids[association.observation_index]
        landmark_id = association.landmark_id
        if association.status == 'new':
            landmark_origins[landmark_id] = truth_id
        writer.writerow([
            elapsed_s, pose_index, association.observation_index, association.status, association.revisit,
            truth_id, landmark_id, landmark_origins.get(landmark_id), correction_m, correction_yaw_deg,
        ])


def main():
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    match_distance = config.get('map_evaluation', {}).get('max_match_distance_m', 1.0)
    if not math.isfinite(match_distance) or match_distance <= 0:
        raise ValueError('map_evaluation.max_match_distance_m must be positive and finite')

    client = load_fsds().FSDSClient()

    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    log_path = log_dir / f'slam_accuracy_{timestamp}.csv'
    with (
        suppress(KeyboardInterrupt),
        log_path.open('x', newline='', encoding='utf-8', buffering=1) as log,
        ExitStack() as on_exit,
    ):
        writer = csv.writer(log)
        writer.writerow([
            'elapsed_s', 'pose_index',
            'truth_x_m', 'truth_y_m', 'truth_yaw_deg',
            'slam_x_m', 'slam_y_m', 'slam_yaw_deg',
            'position_error_m', 'yaw_error_deg',
            'odom_x_m', 'odom_y_m', 'odom_yaw_deg',
            'odom_position_error_m', 'odom_yaw_error_deg',
        ])
        print(f'SLAM accuracy log: {log_path.resolve()}')
        association_log_path = log_dir / f'cone_associations_{timestamp}.csv'
        association_log = on_exit.enter_context(association_log_path.open('x', newline='', encoding='utf-8'))
        association_writer = csv.writer(association_log)
        association_writer.writerow([
            'elapsed_s', 'pose_index', 'observation_index', 'status', 'revisit', 'truth_cone_id', 'landmark_id',
            'landmark_origin_truth_cone_id', 'scan_position_correction_m', 'scan_yaw_correction_deg',
        ])
        landmark_origins: dict[int, int] = {}
        print(f'Cone association log: {association_log_path.resolve()}')

        client.reset()
        referee = client.getRefereeState()

        odometry_model = OdometryModel()
        cone_observation_model = ConeObservationModel(
            referee.cones,
            referee.initial_position.x,
            referee.initial_position.y
        )

        graph = GraphSLAM()

        initial_state = fresh_car_state(client)
        initial_kinematics = initial_state.kinematics_estimated
        initial_truth = ground_truth_pose(initial_kinematics)
        start_time = time.perf_counter()
        truth_origin = gtsam.Pose2(initial_truth.x, initial_truth.y, initial_truth.theta)
        on_exit.callback(write_cone_map_report, log_dir / f'cone_map_{timestamp}.csv', graph,
                         cone_observation_model, truth_origin, match_distance)
        initial_observations = cone_observation_model.observe(initial_truth)

        associations = graph.add_observations(initial_observations)
        graph.update_isam()
        write_accuracy_sample(writer, 0.0, graph, gtsam.Pose2(), odometry_model.get_pose())
        write_associations(association_writer, 0.0, graph.pose_index, associations,
                           cone_observation_model.last_observation_cone_indices, landmark_origins, gtsam.Pose2())

        previous_sim_timestamp = int(initial_state.timestamp)
        previous_heading = initial_truth.theta
        previous_twist = world_twist(initial_kinematics)
        odometry_period = 1.0 / config['odometry']['rate_hz']
        observation_period = 1.0 / config['cone_observation']['rate_hz']
        next_odometry_measurement_time = start_time + odometry_period
        next_cone_observation_time = start_time + observation_period

        while True:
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
            graph.add_odometry(pose_delta, dt)
            previous_sim_timestamp = sim_timestamp
            previous_heading = current_truth.theta
            previous_twist = twist
            next_odometry_measurement_time = current_time + odometry_period

            if observation_due:
                cone_observations = cone_observation_model.observe(current_truth)

                prediction = graph.get_pose_estimate()
                associations = graph.add_observations(cone_observations)
                graph.update_isam()
                pose_truth = truth_origin.between(gtsam.Pose2(
                    current_truth.x, current_truth.y, current_truth.theta,
                ))
                elapsed_s = current_time - start_time
                write_accuracy_sample(writer, elapsed_s, graph, pose_truth, odometry_model.get_pose())
                write_associations(association_writer, elapsed_s, graph.pose_index, associations,
                                   cone_observation_model.last_observation_cone_indices, landmark_origins,
                                   prediction.between(graph.get_pose_estimate()))

                next_cone_observation_time = current_time + observation_period

if __name__ == '__main__':
    main()
