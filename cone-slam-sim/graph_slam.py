import math
from heapq import nsmallest
from typing import NamedTuple

import gtsam
import numpy as np
import yaml
from gtsam.symbol_shorthand import X, L

from cone_loop_closure import verify_cone_revisit
from pose2d import Pose2D

REVISIT_GAP_SCANS = 20
REVISIT_SEARCH_DISTANCE_M = 5.0


class ConeAssociation(NamedTuple):
    observation_index: int
    landmark_id: int
    status: str
    revisit: bool


class GraphSLAM:
    def __init__(self, config=None) -> None:
        if config is None:
            with open('config.yaml', 'r') as file:
                config = yaml.safe_load(file)
        self.config = config

        association_config = self.config.get('data_association', {})
        self.association_k = association_config.get('k', 3)
        self.association_gate = association_config.get('max_squared_mahalanobis', 13.82)
        self.association_candidate_distance = association_config.get('candidate_distance_m', 3.0)
        position_sigma = association_config.get('position_model_error_sigma_m', 0.12)
        if type(self.association_k) is not int or self.association_k < 1:
            raise ValueError('data_association.k must be a positive integer')
        if not math.isfinite(self.association_gate) or self.association_gate <= 0:
            raise ValueError('data_association.max_squared_mahalanobis must be positive and finite')
        if not math.isfinite(self.association_candidate_distance) or self.association_candidate_distance <= 0:
            raise ValueError('data_association.candidate_distance_m must be positive and finite')
        if not math.isfinite(position_sigma) or position_sigma < 0:
            raise ValueError('data_association.position_model_error_sigma_m must be nonnegative and finite')
        self.association_position_variance = position_sigma ** 2

        observation_config = self.config['cone_observation']
        observation_sigmas = np.array([
            observation_config['gaussian_noise_bearing_sigma'],
            observation_config['gaussian_noise_range_sigma'],
        ])
        self.observation_noise = gtsam.noiseModel.Diagonal.Sigmas(observation_sigmas)
        self.observation_covariance = np.diag(observation_sigmas ** 2)

        odometry_config = self.config['odometry']
        position_density = odometry_config.get('position_process_noise_m_per_sqrt_s', 0.075)
        yaw_density = odometry_config.get('yaw_process_noise_rad_per_sqrt_s', 0.0025)
        self.odometry_process_sigmas = np.array([position_density, position_density, yaw_density])
        if not np.all(np.isfinite(self.odometry_process_sigmas) & (self.odometry_process_sigmas >= 0)):
            raise ValueError('odometry process-noise settings must be nonnegative and finite')

        self.graph = gtsam.NonlinearFactorGraph()
        self.pose_index = 0
        self.landmark_index = 0
        self.scan_index = 0
        self.landmark_last_seen: list[int] = []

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
        self._revisit_pending = False

        self.initial = gtsam.Values()
        self.insert_new_value(X(0), gtsam.Pose2(0.0, 0.0, 0.0))

    def add_odometry(self, pose_delta: Pose2D, dt: float) -> None:
        sample_sigmas = np.array([
            self.config['odometry']['gaussian_noise_vx_sigma'] * dt,
            self.config['odometry']['gaussian_noise_vy_sigma'] * dt,
            self.config['odometry']['gaussian_noise_wz_sigma'] * dt,
        ])
        # Model error accumulates with elapsed time even when odometry is sampled more frequently.
        odometry_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.hypot(sample_sigmas, self.odometry_process_sigmas * math.sqrt(dt))
        )

        self.graph.add(gtsam.BetweenFactorPose2(
            X(self.pose_index),
            X(self.pose_index + 1),
            gtsam.Pose2(pose_delta.x, pose_delta.y, pose_delta.theta ),
            odometry_noise
        ))

        previous_pose = self.initial.atPose2(X(self.pose_index))
        delta = gtsam.Pose2(pose_delta.x, pose_delta.y, pose_delta.theta)

        self.insert_new_value(
            X(self.pose_index + 1),
            previous_pose.compose(delta),
        )

        self.pose_index += 1

    def add_observations(self, observations) -> list[ConeAssociation]:
        return self._add_measurements([
            (math.atan2(observation.y, observation.x), math.hypot(observation.x, observation.y))
            for observation in observations
        ])

    def add_observation(self, distance: float, bearing: float) -> None:
        self._add_measurements([(bearing, distance)])

    def _add_measurements(self, measurements: list[tuple[float, float]]) -> list[ConeAssociation]:
        self.scan_index += 1
        if not measurements:
            return []

        # Include pending odometry in the pose estimate and its covariance.
        if self.landmark_index:
            self.update_isam()

        pose_key = X(self.pose_index)
        pose = self.initial.atPose2(pose_key)
        matches, deferred = self._associate(np.asarray(measurements), pose_key, pose)
        associations = []
        for index, (bearing, distance) in enumerate(measurements):
            landmark_id = matches.get(index)
            if landmark_id is None and index in deferred:
                associations.append(ConeAssociation(index, deferred[index], 'deferred', True))
                continue
            if landmark_id is None:
                landmark_id = self.landmark_index
                self.insert_new_value(
                    L(landmark_id),
                    pose.transformFrom(gtsam.Point2(
                        distance * math.cos(bearing),
                        distance * math.sin(bearing),
                    )),
                )
                self.landmark_index += 1
                self.landmark_last_seen.append(self.scan_index)
                associations.append(ConeAssociation(index, landmark_id, 'new', False))
            else:
                revisit = self.scan_index - self.landmark_last_seen[landmark_id] > REVISIT_GAP_SCANS
                self._revisit_pending |= revisit
                self.landmark_last_seen[landmark_id] = self.scan_index
                associations.append(ConeAssociation(index, landmark_id, 'matched', revisit))

            self.graph.add(gtsam.BearingRangeFactor2D(
                pose_key, L(landmark_id), gtsam.Rot2(bearing), distance, self.observation_noise,
            ))
        return associations

    def _associate(self, measurements: np.ndarray, pose_key: int, pose: gtsam.Pose2) -> tuple[dict[int, int], dict[int, int]]:
        if not self.landmark_index:
            return {}, {}

        landmark_keys = [L(index) for index in range(self.landmark_index)]
        landmark_points = np.array([self.initial.atPoint2(key) for key in landmark_keys])
        rotation = pose.rotation().matrix()
        local_points = (landmark_points - pose.translation()) @ rotation
        bearings, ranges = measurements.T
        observed_points = ranges[:, None] * np.column_stack((np.cos(bearings), np.sin(bearings)))
        offsets = observed_points[:, None, :] - local_points
        distances_squared = np.sum(offsets ** 2, axis=2)
        nearby = (distances_squared <= self.association_candidate_distance ** 2) & np.any(local_points != 0.0, axis=1)
        recent = self.scan_index - np.asarray(self.landmark_last_seen) <= REVISIT_GAP_SCANS
        candidate_indices = np.flatnonzero(np.any(nearby, axis=0) & recent)
        matches = self._match_recent(
            measurements, pose_key, rotation, local_points, landmark_keys, candidate_indices, nearby,
        )
        # Search farther for a verified revisit, while reserving the usual radius for deferrals.
        revisit_candidates = (distances_squared <= REVISIT_SEARCH_DISTANCE_M ** 2) & ~recent
        for index in matches:
            revisit_candidates[index] = False
        revisited = verify_cone_revisit(observed_points, local_points, np.argwhere(revisit_candidates))
        matches.update(revisited)
        deferred = {}
        deferred_candidates = revisit_candidates & nearby
        for index in np.flatnonzero(np.any(deferred_candidates, axis=1)):
            if index not in matches:
                deferred[index] = int(np.argmin(np.where(deferred_candidates[index], distances_squared[index], np.inf)))
        return matches, deferred

    def _match_recent(self, measurements, pose_key, rotation, local_points, landmark_keys, candidate_indices, nearby):
        if not candidate_indices.size:
            return {}

        # Query the nearby landmarks together so iSAM2 can share the elimination work.
        covariance_source = self.isam
        if not hasattr(self.isam, 'jointMarginalCovariance'):
            covariance_source = gtsam.Marginals(self.isam.getFactorsUnsafe(), self.initial)
        joint = covariance_source.jointMarginalCovariance([
            pose_key, *(landmark_keys[index] for index in candidate_indices),
        ])
        pose_covariance = joint.at(pose_key, pose_key)

        candidates = [[] for _ in measurements]
        for landmark_index in candidate_indices:
            landmark_key = landmark_keys[landmark_index]
            x, y = local_points[landmark_index]
            distance = math.hypot(x, y)

            # Jacobians of (bearing, range) in Pose2's local coordinates.
            unit_x, unit_y = x / distance, y / distance
            local_jacobian = np.array([
                [-unit_y / distance, unit_x / distance],
                [unit_x, unit_y],
            ])
            landmark_jacobian = local_jacobian @ rotation.T
            landmark_covariance = joint.at(landmark_key, landmark_key)
            covariance = self.observation_covariance + landmark_jacobian @ landmark_covariance @ landmark_jacobian.T
            if self.pose_index != 0:  # The origin is a hard constraint.
                pose_jacobian = -np.column_stack((local_jacobian, [1.0, 0.0]))
                cross = pose_jacobian @ joint.at(pose_key, landmark_key) @ landmark_jacobian.T
                covariance += pose_jacobian @ pose_covariance @ pose_jacobian.T + cross + cross.T
                # Project extra Cartesian prediction uncertainty from sampled odometry into bearing and range.
                covariance[0, 0] += self.association_position_variance / distance ** 2
                covariance[1, 1] += self.association_position_variance

            innovation = measurements - [math.atan2(y, x), distance]
            innovation[:, 0] = (innovation[:, 0] + math.pi) % math.tau - math.pi
            whitened = np.linalg.solve(np.linalg.cholesky(covariance), innovation.T)
            squared_distances = np.sum(whitened ** 2, axis=0)
            accepted = nearby[:, landmark_index] & (squared_distances <= self.association_gate)
            for index in np.flatnonzero(accepted):
                candidates[index].append((squared_distances[index], index, int(landmark_index)))

        # Resolve conflicts by closest pair first, with up to k choices per observation.
        pairs = sorted(pair for choices in candidates for pair in nsmallest(self.association_k, choices))
        matches = {}
        matched_landmarks = set()
        for _, index, landmark_id in pairs:
            if index not in matches and landmark_id not in matched_landmarks:
                matches[index] = landmark_id
                matched_landmarks.add(landmark_id)

        return matches

    def insert_new_value(self, key, value) -> None:
        self.initial.insert(key, value)
        self.pending_values.insert(key, value)

    def get_pose_estimate(self) -> gtsam.Pose2:
        return self.initial.atPose2(X(self.pose_index))

    def get_landmark_estimates(self) -> dict[int, np.ndarray]:
        optimized = self.isam.calculateEstimate()
        return {index: optimized.atPoint2(L(index)) for index in range(self.landmark_index)
                if optimized.exists(L(index))}

    def update_isam(self) -> None:
        if self.graph.size() == 0:
            return

        self.isam.update(self.graph, self.pending_values)
        if self._revisit_pending:
            # The closure can move existing poses and landmarks far from their
            # linearization points. Refresh them before the next scan uses them.
            self.isam.update(force_relinearize=True)
            self._revisit_pending = False
        self.graph = gtsam.NonlinearFactorGraph()
        self.pending_values = gtsam.Values()
        self.initial = self.isam.calculateEstimate()
