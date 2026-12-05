"""
Optimized Delaunay path from the cone map recorded by DelaunayGPS.py.

Input  : the left and right cones mapped on DelaunayGPS's first lap (and its
         lap-1 GPS trail, used only to order the cones and midpoints around the
         loop), saved by DelaunayGPS to cone_map.npz.
Step 1 : Delaunay midpoints of the whole track, ordered around the loop
         (DelaunayGPS.midline_loop, same as the loop DelaunayGPS follows).
Step 2 : straighten the midline by dropping midpoints. Walking around the loop
         from the first midpoint and back to it, for each three consecutive
         midpoints a, b, c: if the straight line a -> c keeps the car (its half
         width plus the cone radius and a safety margin) clear of every cone,
         b is deleted and the next check is a, c, d; otherwise b is kept and
         the next check is b, c, d. The first midpoint is always kept.
Step 3 : (optimized_loop, used by DelaunayGPS from lap 2) the kept midpoints are
         joined by straight lines, smoothed into a closed spline with a speed
         profile (FullDelaunay.build_loop) and accepted only if the spline still
         keeps the car's side MIN_PATH_CLEARANCE clear of every cone.

Usage  : python OptimizedDelaunayPath.py [cone_map.npz]
         or import it and call optimized_path(left, right, trail).
FirstLapDelaunay.py, FullDelaunay.py and DelaunayGPS.py must be in the same
directory as this file.
"""

import sys

import numpy as np

import DelaunayGPS as dg
import FullDelaunay as fd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CAR_WIDTH = 1.5            # m, approx. for the default FSDS car
CONE_RADIUS = 0.15         # m, cone base radius
SAFETY_MARGIN = 0.2        # m, extra space kept between the car's side and a cone
CLEARANCE = CAR_WIDTH / 2 + CONE_RADIUS + SAFETY_MARGIN   # min cone distance from the line
PATH_SMOOTHING = 0.15      # m, RMS deviation the spline through the kept midpoints may smooth out
MIN_PATH_CLEARANCE = 0.0   # m, space the smoothed path must still leave between the car's side and a cone
DENSIFY_DS = 0.5           # m, the kept midpoints' straight lines are sampled this often before smoothing


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
def distance_to_segment(points, a, c):
    """Distance of each point to the line segment a -> c."""
    ac = c - a
    t = np.clip((points - a) @ ac / max(ac @ ac, 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ac), axis=1)


def segment_clear(a, c, cones):
    """True if the car driving straight from a to c stays clear of every cone."""
    return bool(np.all(distance_to_segment(cones, a, c) >= CLEARANCE))


def optimize_midpoints(mids, cones):
    """Drop every midpoint b whose neighbours a, c can be joined without hitting a cone."""
    kept = [mids[0]]                       # a = kept[-1]
    for j in range(1, len(mids)):
        b, c = mids[j], mids[(j + 1) % len(mids)]   # the last c wraps to the first midpoint
        if not segment_clear(kept[-1], c, cones):
            kept.append(b)                 # a -> c hits a cone: keep b, next is b, c, d
        # else: delete b, next is a, c, d
    return np.array(kept)


def optimized_path(left, right, trail):
    """Mapped cones + lap-1 trail -> (all midpoints, optimized midpoints), ordered around the loop."""
    left, right, mids = dg.midline_loop(np.asarray(left), np.asarray(right), np.asarray(trail))
    return mids, optimize_midpoints(mids, np.vstack((left, right)))


def densify(points, ds=DENSIFY_DS):
    """Closed polyline -> points every ~ds metres along its straight segments."""
    out = []
    for a, c in zip(points, np.roll(points, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(c - a) / ds)))
        out.extend(a + (c - a) * k / n for k in range(n))
    return np.array(out)


def optimized_loop(mids, cones):
    """Ordered midpoints + cones -> (path, speeds, kept midpoints), or None if the
    smoothed path would bring the car closer than MIN_PATH_CLEARANCE to a cone."""
    kept = optimize_midpoints(mids, cones)
    path, speeds = fd.build_loop(densify(kept), PATH_SMOOTHING)
    closest = float(np.min(np.linalg.norm(path[:, None, :] - cones[None, :, :], axis=2)))
    if closest < CAR_WIDTH / 2 + CONE_RADIUS + MIN_PATH_CLEARANCE:
        return None
    return path, speeds, kept


# ---------------------------------------------------------------------------
# Report + plot
# ---------------------------------------------------------------------------
def loop_length(points):
    return float(np.sum(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)))


def min_clearance(points, cones):
    """Smallest cone distance from any segment of the closed polyline."""
    return min(float(distance_to_segment(cones, a, c).min())
               for a, c in zip(points, np.roll(points, -1, axis=0)))


def main():
    file = sys.argv[1] if len(sys.argv) > 1 else dg.SAVE_MAP
    data = np.load(file)
    left, right, trail = data["left"], data["right"], data["trail"]
    cones = np.vstack((left, right))
    mids, opt = optimized_path(left, right, trail)

    print(f"{len(left)} left cones, {len(right)} right cones")
    print(f"midpoints: {len(mids)} -> {len(opt)} after optimization")
    print(f"loop length: {loop_length(mids):.1f} m -> {loop_length(opt):.1f} m")
    print(f"closest cone to the path: {min_clearance(mids, cones):.2f} m -> "
          f"{min_clearance(opt, cones):.2f} m (required {CLEARANCE:.2f} m)")

    import matplotlib.pyplot as plt
    plt.figure("Optimized Delaunay path")
    plt.scatter(left[:, 0], left[:, 1], c="orange", s=16, label="left cones")
    plt.scatter(right[:, 0], right[:, 1], c="blue", s=16, label="right cones")
    closed = np.vstack((mids, mids[:1]))
    plt.plot(closed[:, 0], closed[:, 1], ".-", c="gray", lw=1, ms=4, label="Delaunay midline")
    closed = np.vstack((opt, opt[:1]))
    plt.plot(closed[:, 0], closed[:, 1], "o-", c="red", lw=2, ms=5, label="optimized path")
    plt.plot(*opt[0], "g*", ms=14, label="first midpoint")
    plt.axis("equal")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(f"{len(mids)} midpoints -> {len(opt)} kept")
    plt.legend(loc="best")
    plt.show()


if __name__ == "__main__":
    main()
