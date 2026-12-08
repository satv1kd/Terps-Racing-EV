import math
import unittest

import gtsam

from cone_map_report import compare_cone_map
from cone_observation import ConeObservation
from cone_observation_model import ConeObservationModel
from graph_slam import GraphSLAM
from pose2d import Pose2D


class ConeMapReportTest(unittest.TestCase):
    def test_compares_in_start_frame_and_keeps_unmatched_cones(self):
        rows = compare_cone_map(
            {0: (2.1, 0.0), 1: (2.3, 0.0), 2: (4.0, 0.0)},
            [(10.0, 22.0), (10.0, 24.0), (10.0, 27.0)],
            {0, 2},
            gtsam.Pose2(10.0, 20.0, math.pi / 2),
            1.0,
        )

        by_landmark = {row['landmark_id']: row for row in rows if 'landmark_id' in row}
        self.assertEqual(by_landmark[0]['status'], 'matched')
        self.assertEqual(by_landmark[0]['truth_cone_id'], 0)
        self.assertAlmostEqual(by_landmark[0]['truth_x_m'], 2.0)
        self.assertAlmostEqual(by_landmark[0]['truth_y_m'], 0.0)
        self.assertAlmostEqual(by_landmark[0]['position_error_m'], 0.1)
        self.assertEqual(by_landmark[1]['status'], 'unmatched_estimate')
        self.assertEqual(by_landmark[2]['status'], 'unmatched_estimate')
        unmatched_truth = {row['truth_cone_id']: row['status'] for row in rows if 'landmark_id' not in row}
        self.assertEqual(unmatched_truth, {1: 'not_observed', 2: 'missed'})

    def test_only_reports_optimized_landmarks(self):
        slam = GraphSLAM()
        slam.add_observations([ConeObservation(5.0, 1.0)])
        self.assertEqual(slam.get_landmark_estimates(), {})

        slam.update_isam()
        self.assertEqual(set(slam.get_landmark_estimates()), {0})
        self.assertAlmostEqual(slam.get_landmark_estimates()[0][0], 5.0)

    def test_model_remembers_which_truth_cones_were_observed(self):
        model = ConeObservationModel([{'x': 500, 'y': 0}, {'x': -500, 'y': 0}], 0, 0)
        model.observe(Pose2D(0.0, 0.0, 0.0))
        self.assertEqual(model.observed_cone_indices, {0})
        model.observe(Pose2D(0.0, 0.0, math.pi))
        self.assertEqual(model.observed_cone_indices, {0, 1})


if __name__ == '__main__':
    unittest.main()
