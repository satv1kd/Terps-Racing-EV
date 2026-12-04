import csv
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import gtsam

from cone_map_report import write_cone_map_report
from graph_slam import ConeAssociation, GraphSLAM
from pose2d import Pose2D
from run_recording import RunFrame


@dataclass(frozen=True)
class ReportPaths:
    accuracy: Path
    associations: Path
    cone_map: Path


def run_timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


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


class SLAMRun:
    def __init__(self, config, files, log_dir, run_id):
        self.match_distance = config.get('map_evaluation', {}).get('max_match_distance_m', 1.0)
        if not math.isfinite(self.match_distance) or self.match_distance <= 0:
            raise ValueError('map_evaluation.max_match_distance_m must be positive and finite')

        self.graph = GraphSLAM(config)
        self.previous_timestamp = None
        self.truth_origin = None
        self.observed_truth_ids: set[int] = set()
        self.landmark_origins: dict[int, int] = {}

        log_dir.mkdir(parents=True, exist_ok=True)
        self.report_paths = ReportPaths(
            accuracy=log_dir / f'slam_accuracy_{run_id}.csv',
            associations=log_dir / f'cone_associations_{run_id}.csv',
            cone_map=log_dir / f'cone_map_{run_id}.csv',
        )
        accuracy_path = self.report_paths.accuracy
        accuracy_log = files.enter_context(accuracy_path.open('x', newline='', encoding='utf-8', buffering=1))
        self.accuracy_writer = csv.writer(accuracy_log)
        self.accuracy_writer.writerow([
            'elapsed_s', 'pose_index',
            'truth_x_m', 'truth_y_m', 'truth_yaw_deg',
            'slam_x_m', 'slam_y_m', 'slam_yaw_deg',
            'position_error_m', 'yaw_error_deg',
            'odom_x_m', 'odom_y_m', 'odom_yaw_deg',
            'odom_position_error_m', 'odom_yaw_error_deg',
        ])
        print(f'SLAM accuracy log: {accuracy_path.resolve()}')

        association_path = self.report_paths.associations
        association_log = files.enter_context(association_path.open('x', newline='', encoding='utf-8'))
        self.association_writer = csv.writer(association_log)
        self.association_writer.writerow([
            'elapsed_s', 'pose_index', 'observation_index', 'status', 'revisit', 'truth_cone_id', 'landmark_id',
            'landmark_origin_truth_cone_id', 'scan_position_correction_m', 'scan_yaw_correction_deg',
        ])
        print(f'Cone association log: {association_path.resolve()}')

    def process(self, frame: RunFrame):
        if self.previous_timestamp is None:
            if frame.odometry_delta is not None or frame.scan is None:
                raise ValueError('The initial frame must contain a cone scan and no odometry delta')
            self.truth_origin = gtsam.Pose2(frame.truth_pose.x, frame.truth_pose.y, frame.truth_pose.theta)
        else:
            dt = (frame.sim_timestamp_ns - self.previous_timestamp) / 1e9
            if dt <= 0 or frame.odometry_delta is None:
                raise ValueError('Each frame after the first requires a newer simulator timestamp and an odometry delta')
            self.graph.add_odometry(frame.odometry_delta, dt)
        self.previous_timestamp = frame.sim_timestamp_ns

        if (scan := frame.scan) is not None:
            truth = gtsam.Pose2(frame.truth_pose.x, frame.truth_pose.y, frame.truth_pose.theta)
            prediction = self.graph.get_pose_estimate()
            associations = self.graph.add_observations(scan.observations)
            self.graph.update_isam()
            self.observed_truth_ids.update(scan.truth_ids)
            write_accuracy_sample(
                self.accuracy_writer, frame.elapsed_s, self.graph, self.truth_origin.between(truth), scan.odometry_pose,
            )
            write_associations(
                self.association_writer, frame.elapsed_s, self.graph.pose_index, associations,
                scan.truth_ids, self.landmark_origins, prediction.between(self.graph.get_pose_estimate()),
            )

    def write_map(self, truth_cones):
        if self.truth_origin is not None:
            write_cone_map_report(
                self.report_paths.cone_map, self.graph, truth_cones, self.observed_truth_ids,
                self.truth_origin, self.match_distance,
            )
