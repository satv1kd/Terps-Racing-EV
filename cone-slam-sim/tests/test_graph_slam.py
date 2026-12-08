import math
import unittest
from unittest.mock import Mock, patch

import gtsam
import numpy as np
from gtsam.symbol_shorthand import L, X

from cone_loop_closure import verify_cone_revisit
from cone_observation import ConeObservation
from graph_slam import GraphSLAM
from pose2d import Pose2D


class GraphSLAMAssociationTest(unittest.TestCase):
    def setUp(self):
        self.slam = GraphSLAM()

    def seed_map(self, *points):
        self.slam.add_observations([ConeObservation(x, y) for x, y in points])
        self.slam.update_isam()

    def pending_landmarks(self):
        return [self.slam.graph.at(i).keys()[1] for i in range(self.slam.graph.size())]

    def test_reuses_landmark_after_odometry_and_creates_unmatched_landmark(self):
        self.seed_map((5.0, 1.0))
        self.slam.add_odometry(Pose2D(1.0, 0.0, math.pi / 2), 0.1)

        self.slam.add_observations([ConeObservation(1.0, -4.0), ConeObservation(3.0, 2.0)])

        self.assertEqual(self.pending_landmarks(), [L(0), L(1)])
        self.assertEqual(self.slam.landmark_index, 2)
        self.slam.update_isam()
        self.assertEqual(len(self.slam.initial.keys()), 4)

    def test_mahalanobis_distance_accounts_for_bearing_and_range_noise(self):
        self.seed_map((5.08, 0.0), (5.0 * math.cos(0.014), 5.0 * math.sin(0.014)))

        self.slam.add_observation(5.0, 0.0)

        self.assertEqual(self.pending_landmarks(), [L(0)])

    def test_scan_uses_next_neighbor_when_closest_is_already_matched(self):
        self.seed_map((5.0, 0.0), (5.15, 0.0))

        self.slam.add_observations([ConeObservation(5.06, 0.0), ConeObservation(5.02, 0.0)])

        self.assertEqual(self.pending_landmarks(), [L(1), L(0)])
        self.assertEqual(self.slam.landmark_index, 2)

    def test_recent_matching_respects_candidate_distance_per_detection(self):
        self.slam.association_candidate_distance = 0.10
        self.seed_map((14.0, 0.0))
        self.slam.add_odometry(Pose2D(1.0, 0.0, 0.0), 0.1)

        inside, outside = self.slam.add_observations([ConeObservation(13.099, 0.0), ConeObservation(13.0, 0.101)])

        self.assertEqual((inside.status, inside.landmark_id), ('matched', 0))
        self.assertEqual(outside.status, 'new')

    def test_bearing_residual_wraps_across_pi(self):
        self.seed_map((-5.0, 0.01))

        self.slam.add_observations([ConeObservation(-5.0, -0.01)])

        self.assertEqual(self.pending_landmarks(), [L(0)])

    def test_odometry_prediction_error_does_not_duplicate_a_mapped_cone(self):
        self.seed_map((5.0, 0.0))
        self.slam.add_odometry(Pose2D(1.0, 0.0, 0.0), 0.1)

        self.slam.add_observations([ConeObservation(4.3, 0.0), ConeObservation(4.3, 1.3)])

        self.assertEqual(self.pending_landmarks(), [L(0), L(1)])
        self.assertEqual(self.slam.landmark_index, 2)

    def test_reobserved_cones_correct_accumulated_odometry_bias(self):
        cones = [(4.5, 1.1), (6.0, -1.0), (8.0, 2.0), (10.0, -2.0)]
        self.seed_map(*cones)
        for _ in range(10):
            self.slam.add_odometry(Pose2D(0.125, 0.0, 0.0), 0.1)

        self.slam.add_observations([ConeObservation(x - 1.0, y) for x, y in cones])
        self.slam.update_isam()

        self.assertLess(abs(self.slam.get_pose_estimate().x() - 1.0), 0.10)
        self.assertEqual(self.slam.landmark_index, len(cones))

    def test_single_revisited_cone_is_deferred(self):
        self.seed_map((5.0, 0.0), (7.0, 1.0))
        for _ in range(20):
            self.slam.add_observations([])
        self.slam.add_odometry(Pose2D(1.0, 0.0, 0.0), 0.1)

        decision, = self.slam.add_observations([ConeObservation(4.0, 0.0)])

        self.assertEqual(decision.status, 'deferred')
        self.assertEqual(self.pending_landmarks(), [])
        self.assertEqual(self.slam.landmark_index, 2)

    def test_consistent_revisit_reuses_the_mapped_cones(self):
        cones = [(3, -2), (4, 1.8), (6, -2.2), (7, 1.9), (9, -2.3), (10, 1.85), (13, -2.2)]
        self.seed_map(*cones)
        for _ in range(20):
            self.slam.add_observations([])
        self.slam.add_odometry(Pose2D(0.5, 0.0, 0.0), 0.1)

        decisions = self.slam.add_observations([ConeObservation(x - 1.0, y) for x, y in cones])

        self.assertTrue(all(d.status == 'matched' and d.revisit for d in decisions))
        self.assertEqual(self.pending_landmarks(), [L(i) for i in range(len(cones))])

    def test_repeated_cone_layout_has_no_unique_revisit(self):
        observations = np.array([(3, -2), (4, 1.8), (6, -2.2), (7, 1.9), (9, -2.3), (10, 1.85), (13, -2.2)])
        count = len(observations)
        landmarks = np.vstack((observations, observations + [2.0, 0.0]))
        pairs = np.array([(index, index + offset) for index in range(count) for offset in (0, count)])

        self.assertEqual(verify_cone_revisit(observations, landmarks, pairs), {})

    @unittest.skipUnless(hasattr(gtsam.ISAM2, 'jointMarginalCovariance'), 'requires native joint covariance')
    def test_scan_batches_covariance_for_nearby_landmarks_only(self):
        self.seed_map((5.0, 0.0), (5.7, 0.0), (-4.0, 0.0), (30.0, 0.0))
        self.slam.add_odometry(Pose2D(1.0, 0.0, 0.0), 0.1)
        isam = Mock(wraps=self.slam.isam, spec=self.slam.isam)

        with patch.object(self.slam, 'isam', isam):
            self.slam.add_observation(4.0, 0.0)

        isam.jointMarginalCovariance.assert_called_once_with([X(1), L(0), L(1)])
        self.assertEqual(self.pending_landmarks(), [L(0)])


if __name__ == '__main__':
    unittest.main()
