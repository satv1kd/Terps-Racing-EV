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

        self.initial = gtsam.Values()
        self.initial.insert(X(0), gtsam.Pose2(0.0, 0.0, 0.0))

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

        self.initial.insert(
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

        self.initial.insert(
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

        print(self.landmark_index)