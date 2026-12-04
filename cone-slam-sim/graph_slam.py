import gtsam
from gtsam.symbol_shorthand import X, L
import numpy as np
import yaml

from pose2d import Pose2D


class GraphSLAM:
    def __init__(self) -> None:
        with open('config.yaml', 'r') as file:
            self.config = yaml.safe_load(file)

        self.isam = gtsam.ISAM2()
        self.new_factors = gtsam.NonlinearFactorGraph()  # links not yet given to iSAM2
        self.new_values = gtsam.Values()                 # guesses not yet given to iSAM2
        self.estimate = gtsam.Values()                   # latest solved answer
        self.known_cones = set()
        self.pose_index = 0

        # pin the first pose at the origin (very tight, not perfectly fixed)
        prior_noise = gtsam.noiseModel.Diagonal.Sigmas([1e-3, 1e-3, 1e-3])
        self.new_factors.add(gtsam.PriorFactorPose2(X(0), gtsam.Pose2(0.0, 0.0, 0.0), prior_noise))
        self.new_values.insert(X(0), gtsam.Pose2(0.0, 0.0, 0.0))
        self.current_pose = gtsam.Pose2(0.0, 0.0, 0.0)   # best guess of newest pose

        cone_cfg = self.config['cone_observation']
        self.cone_noise = gtsam.noiseModel.Diagonal.Sigmas([
            cone_cfg['gaussian_noise_bearing_sigma'],
            cone_cfg['gaussian_noise_range_sigma']
        ])

    def add_odometry(self, pose_delta: Pose2D, dt: float) -> None:
        odom_cfg = self.config['odometry']
        odem_noise = gtsam.noiseModel.Diagonal.Sigmas([
            max(odom_cfg['gaussian_noise_vx_sigma'] * dt, 1e-4),
            max(odom_cfg['gaussian_noise_vy_sigma'] * dt, 1e-4),
            max(odom_cfg['gaussian_noise_wz_sigma'] * dt, 1e-4)
        ])

        delta = gtsam.Pose2(pose_delta.x, pose_delta.y, pose_delta.theta)
        self.new_factors.add(gtsam.BetweenFactorPose2(
            X(self.pose_index), X(self.pose_index + 1), delta, odem_noise
        ))

        # starting guess for the new pose: previous pose moved by odometry
        self.current_pose = self.current_pose.compose(delta)
        self.pose_index += 1
        self.new_values.insert(X(self.pose_index), self.current_pose)

    def add_cone_observations(self, observations) -> None:
        for obs in observations:
            key = L(obs.cone_id)
            self.new_factors.add(gtsam.BearingRangeFactor2D(
                X(self.pose_index), key,
                gtsam.Rot2.fromAngle(obs.bearing), obs.range,
                self.cone_noise
            ))

            # first time seeing this cone: guess its position from this sighting
            if obs.cone_id not in self.known_cones:
                guess = self.current_pose.transformFrom(np.array([obs.x, obs.y]))
                self.new_values.insert(key, guess)
                self.known_cones.add(obs.cone_id)

    def update(self) -> None:
        self.isam.update(self.new_factors, self.new_values)
        self.estimate = self.isam.calculateEstimate()
        self.new_factors = gtsam.NonlinearFactorGraph()
        self.new_values = gtsam.Values()
        self.current_pose = self.estimate.atPose2(X(self.pose_index))

    def get_path(self):
        return [(self.estimate.atPose2(X(i)).x(), self.estimate.atPose2(X(i)).y())
                for i in range(self.pose_index + 1)]

    def get_cones(self):
        return [self.estimate.atPoint2(L(i)) for i in self.known_cones]