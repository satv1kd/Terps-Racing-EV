import gtsam
from gtsam.symbol_shorthand import X, L
import yaml
import io
import math

from pose2d import Pose2D


class GraphSLAM:
    def __init__(self) -> None:
        with open('config.yaml', 'r') as file:
            self.config = yaml.safe_load(file)

        self.graph = gtsam.NonlinearFactorGraph()
        self.pose_index = 0
        self.landmark_index = 0

        prior_noise = gtsam.noiseModel.Constrained.All(3)
        self.graph.add(gtsam.PriorFactorPose2(
            X(0),
            gtsam.Pose2(0.0, 0.0, 0.0),
            prior_noise
        ))

        params = gtsam.ISAM2Params()
        params.setFactorization("QR")
        self.isam = gtsam.ISAM2(params)
        self.pending_values = gtsam.Values()

        self.initial = gtsam.Values()
        self.insert_new_value(X(0), gtsam.Pose2(0.0, 0.0, 0.0))

    def add_odometry(self, pose_delta: Pose2D, dt: float) -> None:
        odem_noise = gtsam.noiseModel.Diagonal.Sigmas([
            self.config['odometry']['gaussian_noise_vx_sigma'] * dt,
            self.config['odometry']['gaussian_noise_vy_sigma'] * dt,
            self.config['odometry']['gaussian_noise_wz_sigma'] * dt
        ])

        self.graph.add(gtsam.BetweenFactorPose2(
            X(self.pose_index),
            X(self.pose_index + 1),
            gtsam.Pose2(pose_delta.x, pose_delta.y, pose_delta.theta ),
            odem_noise
        ))

        previous_pose = self.initial.atPose2(X(self.pose_index))
        delta = gtsam.Pose2(pose_delta.x, pose_delta.y, pose_delta.theta)

        self.insert_new_value(
            X(self.pose_index + 1),
            previous_pose.compose(delta),
        )

        self.pose_index += 1

    def add_observations(self, observations) -> None:
        for observation in observations:
            self.add_observation(
                math.sqrt(observation.x ** 2 + observation.y ** 2),
                math.atan2(observation.y, observation.x)
            )

    def add_observation(self, distance: float, bearing: float) -> None:
        observation_noise = gtsam.noiseModel.Diagonal.Sigmas([
            self.config['cone_observation']['gaussian_noise_bearing_sigma'],
            self.config['cone_observation']['gaussian_noise_range_sigma']
        ])

        pose = self.initial.atPose2(X(self.pose_index))

        self.insert_new_value(
            L(self.landmark_index),
            pose.transformFrom(gtsam.Point2(
                distance * math.cos(bearing),
                distance * math.sin(bearing)
            ))
        )

        self.graph.add(gtsam.BearingRangeFactor2D(
            X(self.pose_index),
            L(self.landmark_index),
            gtsam.Rot2(bearing),
            distance, observation_noise
        ))

        self.landmark_index += 1

    def insert_new_value(self, key, value) -> None:
        self.initial.insert(key, value)
        self.pending_values.insert(key, value)

    def update_isam(self) -> None:
        if self.graph.size() == 0:
            return

        self.isam.update(self.graph, self.pending_values)
        self.graph = gtsam.NonlinearFactorGraph()
        self.pending_values = gtsam.Values()
        self.initial = self.isam.calculateEstimate()