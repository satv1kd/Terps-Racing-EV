"""
Delaunay midline autonomous driver for the Formula Student Driverless Simulator.

Same sensors as AutonomousExample.py (Lidar + GPS), same settings.json:

{
  "SettingsVersion": 1.2,
  "Vehicles": {
    "FSCar": {
      "DefaultVehicleState": "",
      "EnableCollisionPassthrogh": false,
      "EnableCollisions": true,
      "AllowAPIAlways": true,
      "RC":{
          "RemoteControlID": -1
      },
      "Sensors": {
        "Gps" : {
          "SensorType": 3,
          "Enabled": true
        },
        "Lidar": {
          "SensorType": 6,
          "Enabled": true,
          "X": 1.3, "Y": 0, "Z": 0.1,
          "Roll": 0, "Pitch": 0, "Yaw" : 0,
          "NumberOfLasers": 1,
          "PointsPerScan": 500,
          "VerticalFOVUpper": 0,
          "VerticalFOVLower": 0,
          "HorizontalFOVStart": -90,
          "HorizontalFOVEnd": 90,
          "RotationsPerSecond": 10,
          "DrawDebugPoints": true
        }
      },
      "Cameras": {},
      "X": 0, "Y": 0, "Z": 0,
      "Pitch": 0, "Roll": 0, "Yaw": 0
    }
  }
}

Every control cycle, with no memory of the track (always a "first blind lap"):

    1. lidar scan   -> cone positions (clusters of nearby lidar points)
    2. split cones  -> left boundary / right boundary (lidar has no colours, so
                       each boundary is chained cone-to-cone from the car forward)
    3. Delaunay     -> triangulate all cones, keep edges joining a left cone to a
                       right cone, take their midpoints
    4. spline       -> order the midpoints, smooth them with a scipy spline
    5. control      -> pure pursuit steering, curvature-limited speed (GPS speed)

Frames: FSDS uses ENU, so in the car frame x is forward and y is left.
Steering command: -1 is full left, +1 is full right (25 degrees max).
"""

import sys
import os
import time
import math

import numpy as np
from scipy.spatial import Delaunay, QhullError
from scipy.interpolate import splprep, splev

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Geometry (car frame origin is the rear axle, where pure pursuit is computed)
WHEELBASE = 1.55             # m, approx. for the default FSDS car
LIDAR_X = 1.3                # m, lidar ahead of the pawn centre (settings.json)
REAR_AXLE_X = -WHEELBASE / 2  # m, rear axle relative to the pawn centre
MAX_STEER_ANGLE = math.radians(25)

# Perception
CONE_RANGE = 12.0            # m, ignore cones further than this from the lidar
CLUSTER_GAP = 0.15           # m, lidar points closer than this are the same cone
MAX_CONE_WIDTH = 0.5         # m, wider clusters are not cones

# Boundary chaining
MAX_CONE_GAP = 6.0           # m, max distance between consecutive boundary cones
MAX_TURN = math.radians(60)  # max heading change between consecutive boundary cones
MAX_TRACK_WIDTH = 6.5        # m, left-right edges longer than this are ignored
HALF_TRACK = 1.75            # m, used when only one boundary is visible

# Control
TARGET_SPEED = 5.0           # m/s on straights
A_LAT = 4.0                  # m/s^2, lateral acceleration limit for corners
MAX_THROTTLE = 0.3
KP_SPEED = 0.15
LOOKAHEAD_MIN = 3.0          # m
LOOKAHEAD_GAIN = 0.4         # s, lookahead = max(MIN, GAIN * speed)

PLOT = False                 # live matplotlib view of each planning cycle


# ---------------------------------------------------------------------------
# 1. Lidar -> cones
# ---------------------------------------------------------------------------
def find_cones(point_cloud):
    """Cluster a flat lidar point cloud [x0,y0,z0,x1,...] into cone centres.

    Points are sorted by bearing so consecutive points sweep across the scene;
    a jump bigger than CLUSTER_GAP starts a new cluster. Returns cones in the
    rear-axle car frame as an [N, 2] array.
    """
    pts = np.asarray(point_cloud, dtype=np.float32)
    if pts.size < 3:
        return np.empty((0, 2))
    pts = pts.reshape(-1, 3)[:, :2]
    pts = pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]

    breaks = np.flatnonzero(np.linalg.norm(np.diff(pts, axis=0), axis=1) > CLUSTER_GAP) + 1
    cones = []
    for group in np.split(pts, breaks):
        if np.ptp(group, axis=0).max() > MAX_CONE_WIDTH:
            continue
        c = group.mean(axis=0)
        if np.hypot(*c) < CONE_RANGE:
            cones.append(c)
    if not cones:
        return np.empty((0, 2))
    # lidar frame -> rear-axle frame
    return np.array(cones) + [LIDAR_X - REAR_AXLE_X, 0.0]


# ---------------------------------------------------------------------------
# 2. Split cones into left / right boundaries
# ---------------------------------------------------------------------------
def split_cones(cones):
    """Chain the left and right track boundaries outward from the car.

    Each side starts at the nearest cone on that side of the car, then
    repeatedly takes the nearest unused cone that is within MAX_CONE_GAP and
    roughly continues the boundary's current direction (jumping across the
    track would be a ~90 degree turn, so it is rejected). The two sides take
    turns so neither can steal the other's cones. Returns (left, right), each
    ordered from the car forward.
    """
    n = len(cones)
    used = np.zeros(n, bool)
    chains, headings = {}, {}
    for side, sign in (("left", 1), ("right", -1)):
        cand = np.flatnonzero(~used & (sign * cones[:, 1] > 0.3) & (np.abs(cones[:, 1]) < MAX_TRACK_WIDTH))
        if cand.size == 0:
            chains[side] = []
            continue
        seed = cand[np.argmin(np.linalg.norm(cones[cand], axis=1))]
        used[seed] = True
        chains[side], headings[side] = [seed], np.array([1.0, 0.0])

    growing = [s for s in chains if chains[s]]
    while growing:
        for side in list(growing):
            last = cones[chains[side][-1]]
            step = cones - last
            dist = np.linalg.norm(step, axis=1)
            cos_turn = (step @ headings[side]) / np.maximum(dist, 1e-6)
            ok = ~used & (dist < MAX_CONE_GAP) & (cos_turn > math.cos(MAX_TURN))
            if not ok.any():
                growing.remove(side)
                continue
            nxt = np.flatnonzero(ok)[np.argmin(dist[ok])]
            used[nxt] = True
            headings[side] = step[nxt] / dist[nxt]
            chains[side].append(nxt)

    return cones[chains["left"]].reshape(-1, 2), cones[chains["right"]].reshape(-1, 2)


# ---------------------------------------------------------------------------
# 3. Delaunay midpoints
# ---------------------------------------------------------------------------
def delaunay_midpoints(left, right):
    """Midpoints of Delaunay edges that join a left cone to a right cone.

    As in DelaunayMidline.py / the F1TENTH planner: triangulate both sides
    together, keep only left-right edges, take their midpoints. The edges form
    a "ladder" between the boundaries; since both boundaries are ordered from
    the car forward, sorting by the ladder position orders the midpoints
    along the track (robust even in hairpins).
    """
    nl, nr = len(left), len(right)
    if nl == 0 or nr == 0:
        return np.empty((0, 2))
    pts = np.vstack((left, right))
    if len(pts) < 3:
        return pts.mean(axis=0, keepdims=True)
    try:
        simplices = Delaunay(pts).simplices
    except QhullError:  # e.g. all cones collinear
        return np.empty((0, 2))

    edges = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)          # left index first
    cross = (edges[:, 0] < nl) & (edges[:, 1] >= nl)
    length = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    edges = edges[cross & (length < MAX_TRACK_WIDTH)]
    if len(edges) == 0:
        return np.empty((0, 2))

    ladder = (edges[:, 0] + 0.5) / nl + (edges[:, 1] - nl + 0.5) / nr
    return pts[edges[np.argsort(ladder, kind="stable")]].mean(axis=1)


def offset_boundary(boundary, sign):
    """Fallback when only one side is visible: shift it HALF_TRACK inward.

    sign = -1 for a left boundary (shift right), +1 for a right boundary.
    """
    if len(boundary) < 2:
        return np.empty((0, 2))
    d = np.gradient(boundary, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    normal_left = np.column_stack((-d[:, 1], d[:, 0]))
    return boundary + sign * HALF_TRACK * normal_left


# ---------------------------------------------------------------------------
# 4. Order + spline-smooth the path
# ---------------------------------------------------------------------------
def build_path(mids):
    """Start the path at the car, append midpoints ahead, smooth with a spline.

    Returns (path [M, 2], curvature [M]) in the car frame.
    """
    path = [np.zeros(2)]
    for p in mids:
        if p[0] < 0.5:                           # behind / beside the car
            continue
        step = p - path[-1]
        if np.linalg.norm(step) < 0.3:           # duplicate
            continue
        if len(path) >= 2 and step @ (path[-1] - path[-2]) < 0:
            continue                             # doubles back
        path.append(p)
    path = np.array(path)
    if len(path) < 2:
        return path, np.zeros(len(path))

    k = min(3, len(path) - 1)
    try:
        tck, _ = splprep(path.T, s=0.5, k=k)
    except (ValueError, TypeError):
        return path, np.zeros(len(path))
    t = np.linspace(0, 1, 50)
    x, y = splev(t, tck)
    if k < 2:                                    # straight line segment
        return np.column_stack((x, y)), np.zeros(len(t))
    dx, dy = splev(t, tck, der=1)
    ddx, ddy = splev(t, tck, der=2)
    kappa = np.abs(dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
    return np.column_stack((x, y)), kappa


def plan(cones):
    """Full planning step: cones (car frame) -> smoothed path + curvature."""
    left, right = split_cones(cones)
    mids = delaunay_midpoints(left, right)
    if len(mids) == 0:                           # only one boundary visible
        mids = offset_boundary(left, -1) if len(left) >= len(right) else offset_boundary(right, +1)
    path, kappa = build_path(mids)
    return path, kappa, left, right, mids


# ---------------------------------------------------------------------------
# 5. Control
# ---------------------------------------------------------------------------
def pure_pursuit(path, speed):
    """Steering command in [-1, 1] toward the path point one lookahead away."""
    lookahead = max(LOOKAHEAD_MIN, LOOKAHEAD_GAIN * speed)
    d = np.linalg.norm(path, axis=1)
    ahead = np.flatnonzero(d >= lookahead)
    if ahead.size:
        target = path[ahead[0]]
    else:  # path shorter than the lookahead: extend its last segment
        e = path[-1] - path[-2]
        target = path[-1] + (lookahead - d[-1]) * e / max(np.linalg.norm(e), 1e-6)
    angle = math.atan(2 * WHEELBASE * target[1] / max(target @ target, 1e-6))
    return float(np.clip(-angle / MAX_STEER_ANGLE, -1, 1))  # left is negative


def speed_control(kappa, speed):
    """Throttle / brake toward a speed set by the sharpest curve in view."""
    v_target = min(TARGET_SPEED, math.sqrt(A_LAT / max(float(np.max(kappa)), 1e-6)))
    err = v_target - speed
    throttle = float(np.clip(KP_SPEED * err, 0, MAX_THROTTLE))
    brake = float(np.clip(-0.1 * err, 0, 0.5)) if err < -0.5 else 0.0
    return throttle, brake


def draw(cones, left, right, mids, path):
    import matplotlib.pyplot as plt
    plt.clf()
    plt.scatter(-cones[:, 1], cones[:, 0], c="gray", s=10)
    if len(left):
        plt.plot(-left[:, 1], left[:, 0], "o-", c="orange", label="left")
    if len(right):
        plt.plot(-right[:, 1], right[:, 0], "o-", c="blue", label="right")
    if len(mids):
        plt.scatter(-mids[:, 1], mids[:, 0], c="k", s=12, label="midpoints")
    plt.plot(-path[:, 1], path[:, 0], c="red", lw=2, label="path")
    plt.axis("equal")
    plt.xlim(-CONE_RANGE, CONE_RANGE)
    plt.ylim(-1, CONE_RANGE + 2)
    plt.legend(loc="upper left")
    plt.pause(0.001)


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

    controls = fsds.CarControls()
    try:
        while True:
            cones = find_cones(client.getLidarData(lidar_name="Lidar").point_cloud)
            vel = client.getGpsData().gnss.velocity
            speed = math.hypot(vel.x_val, vel.y_val)

            path, kappa, left, right, mids = plan(cones) if len(cones) else (np.zeros((1, 2)),) * 5
            if len(path) >= 2:
                controls.steering = pure_pursuit(path, speed)
                controls.throttle, controls.brake = speed_control(kappa, speed)
            else:  # no path: keep steering, coast to a stop
                controls.throttle, controls.brake = 0.0, 0.2
            client.setCarControls(controls)

            if PLOT and len(cones):
                draw(cones, left, right, mids, path)
            time.sleep(0.05)  # ~20 Hz (lidar spins at 10 Hz)
    except KeyboardInterrupt:
        client.setCarControls(fsds.CarControls(throttle=0, steering=0, brake=1))
        client.enableApiControl(False)


if __name__ == "__main__":
    main()
