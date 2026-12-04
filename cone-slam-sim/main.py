import math
import sys
import time
import numpy as np
import yaml
import gtsam
from gtsam.symbol_shorthand import X, L

FSDS_LIB_PATH = r'C:\Projects\Formula-Student-Driverless-Simulator\python'
sys.path.insert(0, FSDS_LIB_PATH)

import fsds

from cone_observation_model import ConeObservationModel
from odometry_model import OdometryModel
from pose2d import Pose2D
from graph_slam import GraphSLAM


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


def to_gtsam(p):
    return gtsam.Pose2(p.x, p.y, p.theta)


def main():
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    client = fsds.FSDSClient()

    true_path, odom_path = [], []

    try:
        referee = client.getRefereeState()

        odometry_model = OdometryModel()
        cone_observation_model = ConeObservationModel(
            referee.cones,
            referee.initial_position.x,
            referee.initial_position.y
        )

        graph = GraphSLAM()

        previous_time = time.perf_counter()
        next_odometry_measurement_time = previous_time
        next_cone_observation_time = previous_time

        # odometry pose and time at the last graph pose (keyframe)
        last_key_pose = odometry_model.get_pose()
        last_key_time = previous_time

        while True:
            kinematics = client.simGetGroundTruthKinematics()
            current_time = time.perf_counter()

            if current_time >= next_odometry_measurement_time:
                dt = current_time - previous_time
                previous_time = current_time

                # FSDS velocity is in the world frame; rotate it into the car frame
                yaw = quaternion_to_yaw_rad(kinematics.orientation)
                vx_world = kinematics.linear_velocity.x_val
                vy_world = kinematics.linear_velocity.y_val
                vx_car = np.cos(yaw) * vx_world + np.sin(yaw) * vy_world
                vy_car = -np.sin(yaw) * vx_world + np.cos(yaw) * vy_world

                # integrate odometry every tick (no graph pose here)
                odometry_model.update_pose(
                    vx_car,
                    vy_car,
                    kinematics.angular_velocity.z_val,
                    dt
                )

                p = odometry_model.get_pose()
                odom_path.append((p.x, p.y))
                true_path.append((kinematics.position.x_val, kinematics.position.y_val))

                next_odometry_measurement_time = (
                    current_time + (1.0 / config['odometry']['rate_hz'])
                )

            if current_time >= next_cone_observation_time:
                # new graph pose: one link covering all motion since the last one
                key_pose = odometry_model.get_pose()
                delta = to_gtsam(last_key_pose).between(to_gtsam(key_pose))
                graph.add_odometry(
                    Pose2D(delta.x(), delta.y(), delta.theta()),
                    current_time - last_key_time
                )
                last_key_pose = key_pose
                last_key_time = current_time

                cone_observations = cone_observation_model.observe(
                    Pose2D(
                        kinematics.position.x_val,
                        kinematics.position.y_val,
                        quaternion_to_yaw_rad(kinematics.orientation)
                    )
                )

                # give the sightings to SLAM and solve
                graph.add_cone_observations(cone_observations)
                graph.update()

                next_cone_observation_time = (
                    current_time + (1.0 / config['cone_observation']['rate_hz'])
                )

    except KeyboardInterrupt:
        import matplotlib.pyplot as plt
        print(f"graph poses: {graph.pose_index + 1}, odometry ticks: {len(odom_path)}, cones mapped: {len(graph.known_cones)}")
        t, o = np.array(true_path), np.array(odom_path)
        plt.plot(t[:, 0], t[:, 1], 'k-', label='true')
        plt.plot(o[:, 0], o[:, 1], 'r--', label='odometry')
        s = np.array(graph.get_path())
        plt.plot(s[:, 0], s[:, 1], 'b-', label='SLAM')
        tc = np.array(cone_observation_model.cones)
        plt.plot(tc[:, 0], tc[:, 1], '.', color='gray', label='true cones')
        ec = np.array(graph.get_cones())
        if len(ec): plt.plot(ec[:, 0], ec[:, 1], 'bx', label='SLAM cones')
        plt.axis('equal'); plt.legend(); plt.show()


if __name__ == '__main__':
    main()