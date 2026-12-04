import math
import unittest
from unittest.mock import patch

from odometry_model import OdometryModel


class OdometryIntegrationTest(unittest.TestCase):
    def test_integrates_velocity_endpoints_in_previous_pose_frame(self):
        model = OdometryModel()

        with patch('odometry_model.np.random.normal', return_value=0):
            delta = model.update_from_world_twists(
                (0.0, 0.0, 0.0), (0.0, 4.0, 2.0), math.pi / 2, 0.1,
            )

        self.assertAlmostEqual(delta.x, 0.2)
        self.assertAlmostEqual(delta.y, 0.0)
        self.assertAlmostEqual(delta.theta, 0.1)


if __name__ == '__main__':
    unittest.main()
