"""
GPS cone-map Delaunay driver for the Formula Student Driverless Simulator.

Lap 1  : blind first lap, exactly as FullDelaunay.py (lidar cones -> left/right
         boundaries -> Delaunay midpoints -> spline -> pure pursuit), recording
         the car's GPS position every SPACING metres. Only the left and right
         cone whose Delaunay midpoint is the next one ahead of the car are
         mapped: they are close to the car, so their world position (car GPS
         position + cone position relative to the car) is accurate, unlike
         cones seen far away. Each cone is added once; a cone within
         MERGE_RADIUS of an already mapped cone is skipped. With PLOT_LIVE_MAP the map is drawn in a
         "Cone map" window while it is being built; with PLOT_MAP the same
         window then shows the finished map and the loop to follow.
Lap 2+ : once the car is back at its start position, the map holds the whole
         track. The Delaunay midline of all mapped cones is ordered
         along the lap-1 GPS trail, smoothed into a closed spline with a speed
         profile (FullDelaunay.build_loop) and followed with FullDelaunay's
         follow_loop for the rest of the run. With OPTIMIZE_PATH the loop is
         first straightened by OptimizedDelaunayPath.py (midpoints dropped
         where the car can drive straight past them without hitting a cone);
         if that path fails its cone-clearance check the plain midline is used.

Sensors: Lidar + GPS only, same settings.json as FirstLapDelaunay.py.
FirstLapDelaunay.py and FullDelaunay.py must be in the same directory as this file.
"""

import sys
import os
import time
import math

import numpy as np

import FirstLapDelaunay as fl
import FullDelaunay as fd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MERGE_RADIUS = 1.0         # m, a cone this close to a mapped cone is already mapped
MIDLINE_SMOOTHING = 0.07   # m, RMS deviation the midline spline may smooth out
MIN_LOOP_MIDPOINTS = 8     # fewer than this and the lap-1 GPS trail is followed instead
PLOT_MAP = True            # plot the finished cone map and loop once lap 1 is done
PLOT_LIVE_MAP = True       # plot the cone map as it is built during lap 1
LIVE_MAP_EVERY = 5         # control cycles between live map redraws (~4 Hz at 20 Hz)
OPTIMIZE_PATH = True       # follow OptimizedDelaunayPath's straightened loop instead of the midline
SAVE_MAP = "cone_map.npz"  # file the finished map (left, right, trail) is saved to; "" = don't save


# ---------------------------------------------------------------------------
# Whole-track midline from the cone map
# ---------------------------------------------------------------------------
def midline_loop(left, right, trail):
    """Mapped cones + lap-1 GPS trail -> (left, right, midpoints), all ordered along the trail.

    delaunay_midpoints' ladder order breaks where the loop wraps around, so the
    cones and midpoints are ordered by their closest trail point instead, and
    stray (far from the trail) and duplicate midpoints are dropped.
    """
    def along(points):
        """Index of each point's closest trail point, and the distance to it."""
        d = np.linalg.norm(points[:, None, :] - trail[None, :, :], axis=2)
        return d.argmin(axis=1), d.min(axis=1)

    left = left[np.argsort(along(left)[0], kind="stable")]
    right = right[np.argsort(along(right)[0], kind="stable")]
    mids = fl.delaunay_midpoints(left, right)
    idx, dist = along(mids)
    near = dist < fl.MAX_TRACK_WIDTH / 2
    loop = []
    for p in mids[near][np.argsort(idx[near], kind="stable")]:
        if not loop or np.linalg.norm(p - loop[-1]) >= 0.3:
            loop.append(p)
    return left, right, np.array(loop).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Driver: lap 1 blind while mapping cones, then follow the map's midline loop
# ---------------------------------------------------------------------------
class GpsMapDriver(fd.Driver):
    def __init__(self):
        super().__init__()
        self.cones = []      # mapped cones: [x, y, side], side 0 = left, 1 = right
        self.map_figure = None
        self.live = None     # live map artists: (axes, left, right, trail, car)
        self.cycles = 0

    def step(self, point_cloud, gnss):
        controls = super().step(point_cloud, gnss)
        if self.map_figure is not None:      # keep the map window responsive
            self.map_figure.canvas.flush_events()
        return controls

    # -- lap 1 ---------------------------------------------------------------
    def first_lap(self, point_cloud, xy, speed):
        if not self.trail or np.linalg.norm(xy - self.trail[-1]) >= fd.SPACING:
            self.trail.append(xy)
        to_start = np.linalg.norm(xy - self.trail[0])
        if to_start > fd.LEAVE_RADIUS:
            self.left_start = True
        elif self.left_start and to_start < fd.FINISH_RADIUS:
            self.loop = self.build_map_loop()
            print(f"stored loop: {len(self.loop[0])} points, "
                  f"{len(self.loop[0]) * fd.LOOP_DS:.0f} m - following it from now on")
            return self.follow_loop(xy, speed)

        cones = fl.find_cones(point_cloud)
        path, kappa, left, right, mids = fl.plan(cones) if len(cones) else (np.zeros((1, 2)),) * 5
        if len(cones):
            self.add_to_map(left, right, mids, xy)

        if len(path) < 2:                        # no path: keep steering, coast
            return self.steer, 0.0, 0.2
        self.steer = fl.pure_pursuit(path, speed)
        if fl.PLOT:
            fl.draw(cones, left, right, mids, path)
        self.cycles += 1
        if PLOT_LIVE_MAP and self.cycles % LIVE_MAP_EVERY == 0:
            self.draw_live_map(xy)
        return (self.steer, *fl.speed_control(kappa, speed))

    def add_to_map(self, left, right, mids, xy):
        """Map the left/right cone pair of the next midpoint ahead (world frame), once."""
        ahead = mids[mids[:, 0] >= 0.5] if len(left) and len(right) else []
        if len(ahead) == 0:
            return
        # each Delaunay midpoint is the mean of one left and one right cone: find that pair
        pairs = (left[:, None, :] + right[None, :, :]) / 2
        i, j = np.unravel_index(np.argmin(np.linalg.norm(pairs - ahead[0], axis=2)), pairs.shape[:2])
        if np.linalg.norm(pairs[i, j] - ahead[0]) > 1e-6:
            return                               # one-sided fallback midpoint, no cone pair
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        axle = xy + fl.REAR_AXLE_X * np.array([c, s])
        for side, cone in ((0, left[i]), (1, right[j])):
            p = cone @ np.array([[c, s], [-s, c]]) + axle
            if self.cones and np.min(np.linalg.norm(np.array(self.cones)[:, :2] - p, axis=1)) < MERGE_RADIUS:
                continue                         # already mapped
            self.cones.append([p[0], p[1], side])

    # -- closed loop -----------------------------------------------------------
    def build_map_loop(self):
        """Cone map -> Delaunay midline of the whole track -> closed loop (path, speeds)."""
        mapped = np.array(self.cones).reshape(-1, 3)
        trail = np.array(self.trail)
        left, right, loop = midline_loop(mapped[mapped[:, 2] == 0, :2], mapped[mapped[:, 2] == 1, :2], trail)
        print(f"cone map: {len(left)} left, {len(right)} right; {len(loop)} midline points")
        if SAVE_MAP:
            np.savez(SAVE_MAP, left=left, right=right, trail=trail)
            print(f"cone map saved to {os.path.abspath(SAVE_MAP)}")

        if len(loop) < MIN_LOOP_MIDPOINTS:
            print("warning: not enough midline points; following the lap-1 GPS trail instead")
            path, speeds = fd.build_loop(self.trail)
        else:
            path, speeds = fd.build_loop(loop, MIDLINE_SMOOTHING)
        kept = None
        if OPTIMIZE_PATH and len(loop) >= MIN_LOOP_MIDPOINTS:
            import OptimizedDelaunayPath as odp  # imported here: it imports this file
            optimized = odp.optimized_loop(loop, np.vstack((left, right)))
            if optimized is None:
                print("warning: optimized path too close to the cones; following the midline instead")
            else:
                path, speeds, kept = optimized
                print(f"optimized path: {len(loop)} -> {len(kept)} midpoints")
        if PLOT_MAP:
            self.draw_map(left, right, loop, trail, path, kept)
        return path, speeds

    def draw_live_map(self, xy):
        """Update the world-frame cone map window while lap 1 is being driven."""
        import matplotlib.pyplot as plt
        if self.live is None:
            previous = plt.gcf() if plt.get_fignums() else None
            self.map_figure = plt.figure("Cone map")
            ax = self.map_figure.gca()
            self.live = (ax,
                         ax.scatter([], [], c="orange", s=16, label="left cones"),
                         ax.scatter([], [], c="blue", s=16, label="right cones"),
                         ax.plot([], [], c="gray", lw=1, ls="--", label="GPS trail")[0],
                         ax.plot([], [], "r^", ms=9, label="car")[0])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_title("Cone map (lap 1)")
            ax.legend(loc="best")
            plt.show(block=False)
            if previous is not None:             # FirstLapDelaunay's plot keeps drawing to its own figure
                plt.figure(previous.number)
        ax, left_art, right_art, trail_art, car_art = self.live

        mapped = np.array(self.cones).reshape(-1, 3)
        left_art.set_offsets(mapped[mapped[:, 2] == 0, :2])
        right_art.set_offsets(mapped[mapped[:, 2] == 1, :2])
        trail = np.array(self.trail)
        trail_art.set_data(trail[:, 0], trail[:, 1])
        car_art.set_data([xy[0]], [xy[1]])

        everything = np.vstack((mapped[:, :2], trail))
        lo, hi = everything.min(axis=0) - 5, everything.max(axis=0) + 5
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        self.map_figure.canvas.draw_idle()       # step() flushes the window events

    def draw_map(self, left, right, mids, trail, path, kept=None):
        """Show the cone map, the lap-1 GPS trail, the midpoints and the loop to follow."""
        import matplotlib.pyplot as plt
        self.live = None
        self.map_figure = plt.figure("Cone map")
        plt.clf()
        plt.scatter(left[:, 0], left[:, 1], c="orange", s=16, label="left cones")
        plt.scatter(right[:, 0], right[:, 1], c="blue", s=16, label="right cones")
        plt.plot(trail[:, 0], trail[:, 1], c="gray", lw=1, ls="--", label="lap-1 GPS trail")
        if len(mids):
            plt.scatter(mids[:, 0], mids[:, 1], c="k", s=6, label="midpoints")
        closed = np.vstack((path, path[:1]))
        plt.plot(closed[:, 0], closed[:, 1], c="red", lw=2, label="loop to follow")
        if kept is not None:
            plt.scatter(kept[:, 0], kept[:, 1], c="red", s=30, zorder=3, label="optimized midpoints")
        plt.plot(*trail[0], "g*", ms=14, label="start")
        plt.axis("equal")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Track map after lap 1")
        plt.legend(loc="best")
        plt.show(block=False)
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

    driver = GpsMapDriver()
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
