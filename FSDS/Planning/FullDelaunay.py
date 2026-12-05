"""
Full Delaunay driver for the Formula Student Driverless Simulator.

Lap 1  : blind first lap, exactly as FirstLapDelaunay.py (lidar cones ->
         left/right boundaries -> Delaunay midpoints -> spline -> pure pursuit),
         while recording the car's GPS position every SPACING metres.
Lap 2+ : once the car is back at its start position, the recorded positions
         are fitted with a closed (periodic) scipy spline. The car then ignores
         the cones and follows that stored loop with pure pursuit, at a speed
         profile planned over the whole loop (so it can go faster than lap 1).

Sensors: Lidar + GPS only, same settings.json as FirstLapDelaunay.py.
FirstLapDelaunay.py must be in the same directory as this file.

World frame: the simulator's ENU frame (X = the car's starting forward
direction, Y = its starting left, yaw counter-clockwise), rebuilt from GPS.
FSDS converts the car's ENU position to latitude/longitude with AirSim's
nedToGeodetic, which takes longitude from X and latitude from Y, so
X = longitude offset and Y = latitude offset. GPS velocity is already ENU.
Heading is the direction of the GPS velocity (needs the car moving).
"""

import sys
import os
import time
import math

import numpy as np
from scipy.interpolate import splprep, splev

import FirstLapDelaunay as fl

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Recording / lap detection (lap 1)
SPACING = 0.5            # m, record a GPS point every SPACING metres
LEAVE_RADIUS = 15.0      # m, car must first get this far from the start...
FINISH_RADIUS = 3.0      # m, ...then come back this close to finish lap 1

# Stored loop
LOOP_SMOOTHING = 0.25    # m, roughly the RMS deviation the spline may smooth out
LOOP_DS = 0.2            # m, spacing of the resampled loop

# Control on the stored loop (lap 2+)
RACE_SPEED = 10.0        # m/s on straights
RACE_A_LAT = 3.0         # m/s^2, lateral acceleration limit in corners --- Originaly 5.0 but had collisions with cones on tight corners
RACE_A_BRAKE = 4.0       # m/s^2, deceleration used to plan braking before corners
RACE_MAX_THROTTLE = 0.5
RACE_KP_SPEED = 0.15

EARTH_RADIUS = 6378137.0  # m


# ---------------------------------------------------------------------------
# GPS -> local world frame
# ---------------------------------------------------------------------------
def gps_to_local(gnss, origin):
    """GPS fix -> (position [X, Y], velocity [vX, vY]) in the ENU frame, metres.

    Longitude follows X and latitude follows Y (see the module docstring);
    the GPS velocity is already (vX, vY, vZ) in ENU.
    """
    lat, lon = gnss.geo_point.latitude, gnss.geo_point.longitude
    x = math.radians(lon - origin[1]) * EARTH_RADIUS * math.cos(math.radians(origin[0]))
    y = math.radians(lat - origin[0]) * EARTH_RADIUS
    return np.array([x, y]), np.array([gnss.velocity.x_val, gnss.velocity.y_val])


# ---------------------------------------------------------------------------
# Build the stored loop
# ---------------------------------------------------------------------------
def build_loop(points, smoothing=LOOP_SMOOTHING):
    """Fit a closed spline through the lap-1 positions.

    Returns (path [N, 2], speeds [N]) resampled every LOOP_DS metres, where
    speeds is the target speed at each point: limited by curvature
    (v <= sqrt(a_lat / kappa)) and by braking distance to the next corner.
    """
    pts = np.array(points)
    while len(pts) > 3 and np.linalg.norm(pts[-1] - pts[0]) < SPACING:
        pts = pts[:-1]                           # drop tail overlapping the start
    pts = np.vstack((pts, pts[:1]))              # per=1 wants the loop closed
    tck, _ = splprep(pts.T, s=len(pts) * smoothing**2, per=1)

    length = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
    t = np.linspace(0, 1, int(length / LOOP_DS), endpoint=False)
    x, y = splev(t, tck)
    dx, dy = splev(t, tck, der=1)
    ddx, ddy = splev(t, tck, der=2)
    kappa = np.abs(dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
    path = np.column_stack((x, y))

    speeds = np.minimum(RACE_SPEED, np.sqrt(RACE_A_LAT / np.maximum(kappa, 1e-6)))
    ds = np.linalg.norm(np.roll(path, -1, axis=0) - path, axis=1)
    n = len(path)
    for _ in range(2):                           # two passes so braking wraps around
        for i in range(n - 1, -1, -1):
            speeds[i] = min(speeds[i], math.sqrt(speeds[(i + 1) % n] ** 2 + 2 * RACE_A_BRAKE * ds[i]))
    return path, speeds


# ---------------------------------------------------------------------------
# Driver: lap 1 blind, then follow the stored loop
# ---------------------------------------------------------------------------
class Driver:
    def __init__(self):
        self.origin = None       # first GPS fix (lat, lon)
        self.trail = []          # lap-1 positions, world frame
        self.left_start = False
        self.loop = None         # (path, speeds) once lap 1 is done
        self.idx = None          # closest loop index
        self.yaw = 0.0
        self.steer = 0.0
        self.laps = 0
        self.lap_start = time.time()

    def step(self, point_cloud, gnss):
        """One control cycle -> (steering, throttle, brake)."""
        if self.origin is None:
            self.origin = (gnss.geo_point.latitude, gnss.geo_point.longitude)
        xy, vel = gps_to_local(gnss, self.origin)
        speed = float(np.hypot(*vel))
        if speed > 0.5:                          # heading only valid while moving
            self.yaw = math.atan2(vel[1], vel[0])

        if self.loop is None:
            return self.first_lap(point_cloud, xy, speed)
        return self.follow_loop(xy, speed)

    # -- lap 1 ---------------------------------------------------------------
    def first_lap(self, point_cloud, xy, speed):
        if not self.trail or np.linalg.norm(xy - self.trail[-1]) >= SPACING:
            self.trail.append(xy)

        to_start = np.linalg.norm(xy - self.trail[0])
        if to_start > LEAVE_RADIUS:
            self.left_start = True
        elif self.left_start and to_start < FINISH_RADIUS:
            # Lap 1 itself is counted when the car crosses the loop's start,
            # just ahead (see follow_loop).
            self.loop = build_loop(self.trail)
            print(f"stored loop: {len(self.loop[0])} points, "
                  f"{len(self.loop[0]) * LOOP_DS:.0f} m - following it from now on")
            return self.follow_loop(xy, speed)

        cones = fl.find_cones(point_cloud)
        path, kappa, left, right, mids = fl.plan(cones) if len(cones) else (np.zeros((1, 2)),) * 5
        if len(path) < 2:                        # no path: keep steering, coast
            return self.steer, 0.0, 0.2
        self.steer = fl.pure_pursuit(path, speed)
        if fl.PLOT:
            fl.draw(cones, left, right, mids, path)
        return (self.steer, *fl.speed_control(kappa, speed))

    # -- lap 2+ --------------------------------------------------------------
    def follow_loop(self, xy, speed):
        path, speeds = self.loop
        n = len(path)

        # Closest loop point; after the first search, only look near the last
        # one so the car never "jumps" to a part of the track passing nearby.
        if self.idx is None:
            self.idx = int(np.argmin(np.linalg.norm(path - xy, axis=1)))
        else:
            window = (self.idx + np.arange(-20, 80)) % n
            new = int(window[np.argmin(np.linalg.norm(path[window] - xy, axis=1))])
            if new < self.idx - n // 2:          # wrapped past the start
                self.finish_lap()
            self.idx = new

        # Next ~25 m of the loop in the rear-axle car frame -> pure pursuit.
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        axle = xy + fl.REAR_AXLE_X * np.array([c, s])
        ahead = path[(self.idx + np.arange(int(25 / LOOP_DS))) % n] - axle
        self.steer = fl.pure_pursuit(ahead @ np.array([[c, -s], [s, c]]), speed)

        # Speed from the loop's planned profile (next 2 m, to cover GPS lag).
        v_target = float(np.min(speeds[(self.idx + np.arange(int(2 / LOOP_DS))) % n]))
        err = v_target - speed
        throttle = float(np.clip(RACE_KP_SPEED * err, 0, RACE_MAX_THROTTLE))
        brake = float(np.clip(-0.1 * err, 0, 0.5)) if err < -0.5 else 0.0
        return self.steer, throttle, brake

    def finish_lap(self):
        self.laps += 1
        now = time.time()
        print(f"lap {self.laps} done in {now - self.lap_start:.1f} s")
        self.lap_start = now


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

    driver = Driver()
    controls = fsds.CarControls()
    try:
        while True:
            point_cloud = client.getLidarData(lidar_name="Lidar").point_cloud
            gnss = client.getGpsData().gnss
            controls.steering, controls.throttle, controls.brake = driver.step(point_cloud, gnss)
            client.setCarControls(controls)
            time.sleep(0.05)  # ~20 Hz (lidar spins at 10 Hz, GPS updates at 10 Hz)
    except KeyboardInterrupt:
        client.setCarControls(fsds.CarControls(throttle=0, steering=0, brake=1))
        client.enableApiControl(False)


if __name__ == "__main__":
    main()
