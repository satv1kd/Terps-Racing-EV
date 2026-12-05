"""
Delaunay driver with a SLAM cone map for the Formula Student Driverless Simulator.

Lap 1  : drives blind exactly as FullDelaunay.py / FirstLapDelaunay.py (lidar
         cones -> left/right boundaries -> Delaunay midpoints -> spline -> pure
         pursuit). Every new lidar scan is also added to the GTSAM GraphSLAM
         cone map from cone-slam-sim/graph_slam.py:
           - odometry     = change in the car's rear-axle GPS pose between scans
           - observations = the scan's lidar cones (rear-axle car frame)
         Each time FirstLapDelaunay splits a scan into left / right boundaries,
         the mapped cone behind each boundary cone gets a left or right vote.
Close  : once the car is back at the start and SLAM has re-recognised a cone
         it mapped before leaving the start (a verified revisit), the map is a
         closed loop. Cones seen at least MIN_SIGHTINGS times are labelled by
         majority vote.
Lap 2+ : Delaunay midline of the whole labelled map (FirstLapDelaunay's
         delaunay_midpoints), ordered along the lap-1 driving trail, smoothed
         into a closed spline with a speed profile (FullDelaunay.build_loop)
         and followed with FullDelaunay's follow_loop for the rest of the run.

Sensors: Lidar + GPS only, same settings.json as FirstLapDelaunay.py.
FirstLapDelaunay.py and FullDelaunay.py must be in the same directory as this
file, and the cone-slam-sim folder must be in a parent directory (TerpsEV).
SLAM noise and data-association settings: slam_config.yaml next to this file.

Frames: world = FullDelaunay's ENU frame rebuilt from GPS. SLAM's map frame is
the car's rear-axle pose at the first lidar scan; map points are moved into
the world frame before planning.
"""

import sys
import os
import time
import math
from pathlib import Path

import numpy as np

import FirstLapDelaunay as fl
import FullDelaunay as fd


def _find_slam_dir():
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "cone-slam-sim"
        if (candidate / "graph_slam.py").is_file():
            return candidate
    raise ImportError("cone-slam-sim/graph_slam.py not found in any parent directory")


sys.path.append(str(_find_slam_dir()))
import gtsam                                   # noqa: E402
from graph_slam import GraphSLAM               # noqa: E402
from cone_observation import ConeObservation   # noqa: E402
from pose2d import Pose2D                      # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SLAM_CONFIG = Path(__file__).with_name("slam_config.yaml")

MAX_GPS_EXTRAPOLATION = 0.2   # s, max GPS -> lidar time difference bridged with the GPS velocity / yaw rate
CONE_CENTRE_OFFSET = 0.08     # m, lidar clusters sit on a cone's near face; SLAM gets them moved this far back
                              # (measured on 0.1 m radius ray-cast cones: check against FSDS's cones)

# Cone map -> track
MIN_SIGHTINGS = 3             # scans a landmark must be matched in to count as a real cone
MAX_MIDLINE_OFFSET = fl.MAX_TRACK_WIDTH / 2  # m, midpoints further from the lap-1 trail are dropped
MIN_MIDPOINT_SPACING = 0.3    # m, closer midpoints are duplicates (as in FirstLapDelaunay.build_path)
MIN_LOOP_MIDPOINTS = 8        # fewer than this and the lap-1 GPS trail is used instead
MIDLINE_SMOOTHING = 0.07      # m, RMS deviation the midline spline may smooth out

PLOT_MAP = False              # show the finished cone map and loop with matplotlib


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def side_labels(cones, left, right):
    """+1 for cones split_cones put on the left boundary, -1 right, 0 neither."""
    sides = np.zeros(len(cones), dtype=int)
    for boundary, sign in ((left, 1), (right, -1)):
        if len(boundary):
            on_boundary = (cones[:, None, :] == boundary[None, :, :]).all(axis=2).any(axis=1)
            sides[on_boundary] = sign
    return sides


def loop_coordinates(points, trail):
    """Arc length along the closed trail at each point's closest spot, and the distance to it."""
    if len(points) == 0:
        return np.empty(0), np.empty(0)
    start = trail
    seg = np.roll(trail, -1, axis=0) - start          # includes the closing segment
    seg_len = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    rel = points[:, None, :] - start[None, :, :]
    t = np.clip((rel * seg[None]).sum(axis=2) / seg_len**2, 0.0, 1.0)
    dist = np.linalg.norm(rel - t[..., None] * seg[None], axis=2)
    k = dist.argmin(axis=1)
    rows = np.arange(len(points))
    arc = np.concatenate(([0.0], np.cumsum(seg_len)))[k] + t[rows, k] * seg_len[k]
    return arc, dist[rows, k]


def order_along(points, trail):
    """Points sorted by their position along the closed trail."""
    arc, _ = loop_coordinates(points, trail)
    return points[np.argsort(arc, kind="stable")]


def midline_loop(mids, trail):
    """Order the whole-track Delaunay midpoints around the loop and drop strays / duplicates.

    delaunay_midpoints orders midpoints with its left/right "ladder", which
    breaks where a closed loop's boundaries wrap around, so they are re-sorted
    by their position along the lap-1 trail.
    """
    arc, dist = loop_coordinates(mids, trail)
    keep = dist <= MAX_MIDLINE_OFFSET
    mids, arc = mids[keep], arc[keep]
    mids = mids[np.argsort(arc, kind="stable")]
    loop = []
    for p in mids:
        if not loop or np.linalg.norm(p - loop[-1]) >= MIN_MIDPOINT_SPACING:
            loop.append(p)
    while len(loop) > 2 and np.linalg.norm(loop[-1] - loop[0]) < MIN_MIDPOINT_SPACING:
        loop.pop()
    return np.array(loop).reshape(-1, 2)


def draw_map(left, right, other, trail, path):
    import matplotlib.pyplot as plt
    plt.figure("SLAM cone map")
    plt.clf()
    if len(other):
        plt.scatter(other[:, 0], other[:, 1], c="gray", s=10, label="unlabelled")
    plt.scatter(left[:, 0], left[:, 1], c="orange", s=14, label="left")
    plt.scatter(right[:, 0], right[:, 1], c="blue", s=14, label="right")
    plt.plot(trail[:, 0], trail[:, 1], c="gray", lw=1, ls="--", label="lap-1 trail")
    plt.plot(*np.vstack((path, path[:1])).T, c="red", lw=2, label="loop")
    plt.axis("equal")
    plt.legend(loc="upper left")
    plt.pause(0.001)


# ---------------------------------------------------------------------------
# Driver: lap 1 blind + SLAM mapping, then follow the mapped midline loop
# ---------------------------------------------------------------------------
class SlamDriver(fd.Driver):
    def __init__(self):
        super().__init__()
        self.slam = GraphSLAM(config_path=str(SLAM_CONFIG))
        self.map_origin = None      # world rear-axle pose of SLAM pose X(0)
        self.last_pose = None       # world rear-axle pose at the last mapped scan
        self.last_stamp = None      # lidar time stamp of the last mapped scan (ns)
        self.sightings = []         # per landmark: scans it was matched in
        self.votes = []             # per landmark: [left votes, right votes]
        self.start_landmarks = 0    # landmarks mapped before the car left the start
        self.revisited = False      # SLAM re-recognised a start landmark
        self.in_finish = False
        self.gps_stamp = None
        self.gps_heading = None     # heading of the last GPS fix taken while moving
        self.yaw_rate = 0.0         # rad/s, from consecutive GPS headings

    def step(self, lidar, gps):
        """One control cycle -> (steering, throttle, brake)."""
        self.lidar_stamp = int(lidar.time_stamp)
        if int(gps.time_stamp) != self.gps_stamp:
            self.update_yaw_rate(gps)
        self.gnss = gps.gnss
        return super().step(lidar.point_cloud, gps.gnss)

    def update_yaw_rate(self, gps):
        """Yaw rate from the change in GPS velocity heading between fixes (0 when slow)."""
        stamp = int(gps.time_stamp)
        vel = gps.gnss.velocity
        if math.hypot(vel.x_val, vel.y_val) > 0.5:
            heading = math.atan2(vel.y_val, vel.x_val)
            if self.gps_heading is not None and stamp > self.gps_stamp:
                turn = math.remainder(heading - self.gps_heading, math.tau)
                self.yaw_rate = turn / ((stamp - self.gps_stamp) / 1e9)
            self.gps_heading = heading
        else:
            self.gps_heading, self.yaw_rate = None, 0.0
        self.gps_stamp = stamp

    # -- lap 1 ---------------------------------------------------------------
    def first_lap(self, point_cloud, xy, speed):
        cones = fl.find_cones(point_cloud)
        path, kappa, left, right, mids = fl.plan(cones) if len(cones) else (np.zeros((1, 2)),) * 5

        if self.lidar_stamp != self.last_stamp:
            self.map_scan(cones, left, right, xy)

        if self.lap_closed(xy):
            self.loop = self.build_track_loop()
            print(f"stored loop: {len(self.loop[0])} points, "
                  f"{len(self.loop[0]) * fd.LOOP_DS:.0f} m - following it from now on")
            return self.follow_loop(xy, speed)

        # Driving is unchanged from FullDelaunay's first lap.
        if len(path) < 2:                        # no path: keep steering, coast
            return self.steer, 0.0, 0.2
        self.steer = fl.pure_pursuit(path, speed)
        if fl.PLOT:
            fl.draw(cones, left, right, mids, path)
        return (self.steer, *fl.speed_control(kappa, speed))

    def scan_pose(self, xy):
        """World rear-axle pose at the lidar scan time, from the latest GPS fix."""
        _, vel = fd.gps_to_local(self.gnss, self.origin)
        lag = np.clip((self.lidar_stamp - self.gps_stamp) / 1e9, -MAX_GPS_EXTRAPOLATION, MAX_GPS_EXTRAPOLATION)
        yaw = self.yaw + self.yaw_rate * lag
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        axle = xy + vel * lag + fl.REAR_AXLE_X * heading
        return gtsam.Pose2(float(axle[0]), float(axle[1]), yaw)

    def map_scan(self, cones, left, right, xy):
        """Add one lidar scan to the SLAM graph and vote on each cone's side."""
        pose = self.scan_pose(xy)
        if self.map_origin is None:
            self.map_origin = pose
        else:
            delta = self.last_pose.between(pose)
            dt = max((self.lidar_stamp - self.last_stamp) / 1e9, 1e-3)
            self.slam.add_odometry(Pose2D(delta.x(), delta.y(), delta.theta()), dt)
        self.last_pose = pose
        self.last_stamp = self.lidar_stamp

        sides = side_labels(cones, left, right) if len(cones) else np.zeros(0, dtype=int)
        if len(cones):                              # cluster centre -> cone centre, away from the lidar
            rel = cones - [fl.LIDAR_X - fl.REAR_AXLE_X, 0.0]
            cones = cones + CONE_CENTRE_OFFSET * rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        associations = self.slam.add_observations([ConeObservation(float(x), float(y)) for x, y in cones])
        self.slam.update_isam()

        new = self.slam.landmark_index - len(self.sightings)
        self.sightings += [0] * new
        self.votes += [[0, 0] for _ in range(new)]
        for association in associations:
            if association.status == "deferred":     # not added to the graph
                continue
            landmark = association.landmark_id
            self.sightings[landmark] += 1
            side = sides[association.observation_index]
            if side:
                self.votes[landmark][0 if side > 0 else 1] += 1
            if association.revisit and landmark < self.start_landmarks:
                self.revisited = True

    def lap_closed(self, xy):
        """FullDelaunay's lap-1 finish check, plus a SLAM revisit of the start cones."""
        if not self.trail or np.linalg.norm(xy - self.trail[-1]) >= fd.SPACING:
            self.trail.append(xy)
        to_start = np.linalg.norm(xy - self.trail[0])
        if to_start > fd.LEAVE_RADIUS:
            if not self.left_start:
                self.left_start = True
                self.start_landmarks = self.slam.landmark_index
            return False
        if not self.left_start:
            return False
        if to_start < fd.FINISH_RADIUS:
            self.in_finish = True
            return self.revisited
        if self.in_finish:
            print("warning: passed the start without SLAM re-recognising the start cones; "
                  "closing the loop anyway")
            return True
        return False

    # -- closed loop -----------------------------------------------------------
    def build_track_loop(self):
        """Labelled SLAM cone map -> whole-track Delaunay midline -> closed loop (path, speeds)."""
        trail = np.array(self.trail)
        left, right, other = [], [], []
        for landmark, point in self.slam.get_landmark_estimates().items():
            world = np.asarray(self.map_origin.transformFrom(gtsam.Point2(*point)), dtype=float)
            n_left, n_right = self.votes[landmark]
            if self.sightings[landmark] < MIN_SIGHTINGS or n_left == n_right:
                other.append(world)
            else:
                (left if n_left > n_right else right).append(world)
        left = order_along(np.array(left).reshape(-1, 2), trail)
        right = order_along(np.array(right).reshape(-1, 2), trail)
        other = np.array(other).reshape(-1, 2)

        mids = midline_loop(fl.delaunay_midpoints(left, right), trail)
        print(f"cone map: {len(left)} left, {len(right)} right, {len(other)} unlabelled "
              f"or too rarely seen; {len(mids)} midline points")

        loop = None
        if len(mids) >= MIN_LOOP_MIDPOINTS:
            try:
                loop = fd.build_loop(mids, MIDLINE_SMOOTHING)
            except (ValueError, TypeError) as error:
                print(f"warning: midline spline failed ({error})")
        if loop is None:
            print("warning: not enough midline points; following the lap-1 GPS trail instead")
            loop = fd.build_loop(self.trail)
        if PLOT_MAP:
            draw_map(left, right, other, trail, loop[0])
        return loop


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    # adds the fsds package located in the FSDS repo to the python path
    path = os.path.join("PATH TO FSDS/python FOLDER")
    sys.path.insert(0, path)
    import fsds

    client = fsds.FSDSClient()
    client.confirmConnection()
    client.enableApiControl(True)

    driver = SlamDriver()
    controls = fsds.CarControls()
    try:
        while True:
            lidar = client.getLidarData(lidar_name="Lidar")
            gps = client.getGpsData()
            controls.steering, controls.throttle, controls.brake = driver.step(lidar, gps)
            client.setCarControls(controls)
            time.sleep(0.05)  # ~20 Hz (lidar spins at 10 Hz, GPS updates at 10 Hz)
    except KeyboardInterrupt:
        client.setCarControls(fsds.CarControls(throttle=0, steering=0, brake=1))
        client.enableApiControl(False)


if __name__ == "__main__":
    main()
