"""Lidar + Delaunay midline planner for a single F1TENTH car.

Every planning cycle:

    1. lidar scan     -> wall points in the car frame (x forward, y left)
    2. split walls    -> left wall points / right wall points
    3. Delaunay       -> triangulate both walls together, keep triangles that
                         touch both walls, take midpoints of left-right edges
    4. order + smooth -> a short centre path just ahead of the car
    5. pure pursuit   -> steering + speed, tracked until the next replan

This repeats until the car completes one loop of the track: it has to leave
the start area and then return within `--finish-radius` metres of where it
started. It also stops if it hits a wall.

Run from the repo root with the project venv:

    .venv\\Scripts\\python.exe planning\\delaunay_planner.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import pathlib
import time
from dataclasses import dataclass

import jax
import numpy as np
from scipy.spatial import Delaunay

from f1tenth_gym_jax import make
from f1tenth_gym_jax.envs.rendering import WebRenderer

# Single-track model state layout.
X, Y, STEER, VEL, YAW = 0, 1, 2, 3, 4
WHEELBASE = 0.15875 + 0.17145


# --------------------------------------------------------------------------- #
# 1. Lidar -> points
# --------------------------------------------------------------------------- #
def beam_angles(num_beams: int, fov: float) -> np.ndarray:
    """Beam angles in the car frame, matching jax_pf.ray_marching.get_scan.

    get_scan spaces beams by fov/(N-1) * N/(N-1) starting at -fov/2 (a small
    upstream off-by-one), so we reproduce that exactly instead of assuming
    np.linspace(-fov/2, fov/2, N).
    """
    step = fov / (num_beams - 1) * num_beams / (num_beams - 1)
    return -fov / 2.0 + step * np.arange(num_beams)


def scan_to_points(ranges, angles, max_range):
    """Return (points [N,2] in car frame, valid mask) for one scan."""
    valid = ranges < max_range * 0.98  # max-range beams saw nothing
    pts = np.column_stack((ranges * np.cos(angles), ranges * np.sin(angles)))
    return pts, valid


# --------------------------------------------------------------------------- #
# 2. Split into left / right walls
# --------------------------------------------------------------------------- #
def split_walls(pts, valid, ranges, angles, jump=0.6, min_segment=5):
    """Split scan points into (left_wall, right_wall).

    The scan sweeps from behind-right (beam 0) to behind-left (last beam).
    Break it into continuous segments wherever a beam is invalid or two
    consecutive hits are more than `jump` metres apart. Then:

      * the first segment is the right wall, the last is the left wall;
      * any middle segment goes to the side of the "free direction" (the
        deepest point of the scan ahead of the car) it falls on.

    In a turn the outer wall wraps across the front of the car as one
    continuous segment, so it stays attached to the correct side.
    """
    idx = np.flatnonzero(valid)
    if idx.size < 2 * min_segment:
        return np.empty((0, 2)), np.empty((0, 2))

    gaps = np.linalg.norm(np.diff(pts[idx], axis=0), axis=1) > jump
    gaps |= np.diff(idx) > 1
    segments = [s for s in np.split(idx, np.flatnonzero(gaps) + 1) if s.size >= min_segment]
    free = _free_beam(ranges, angles)
    if len(segments) < 2:
        # One continuous curve (e.g. wall straight ahead): cut at deepest beam.
        segments = [idx[idx <= free], idx[idx > free]]

    right = [segments[0]]
    left = [segments[-1]]
    for seg in segments[1:-1]:
        (left if np.median(seg) > free else right).append(seg)

    # Keep each wall in beam order: the right wall then runs from behind the
    # car forward, the left wall from ahead of the car backward.
    return pts[np.sort(np.concatenate(left))], pts[np.sort(np.concatenate(right))]


def _free_beam(ranges, angles, window=np.radians(100)):
    """Index of the centre of the deepest stretch of the scan ahead."""
    ahead = np.abs(angles) < window
    r = np.where(ahead, ranges, -np.inf)
    deep = r >= r.max() - 0.05
    runs = np.split(np.flatnonzero(deep), np.flatnonzero(np.diff(np.flatnonzero(deep)) > 1) + 1)
    widest = max(runs, key=len)
    return int(widest[len(widest) // 2])


# --------------------------------------------------------------------------- #
# 3. Delaunay midpoints
# --------------------------------------------------------------------------- #
def delaunay_midpoints(left, right, max_edge=4.0, spacing=0.25):
    """Midpoints of Delaunay edges that join a left point to a right point.

    Same idea as DelaunayMidline.py: triangulate both walls together, keep
    only triangles with vertices on both walls, and take the midpoint of each
    left-right edge. Edges longer than `max_edge` (wider than any real track)
    are dropped. Walls are thinned to roughly `spacing` metres first so the
    triangulation stays small and well shaped.
    """
    left, right = _thin(left, spacing), _thin(right, spacing)
    if len(left) < 2 or len(right) < 2:
        return np.empty((0, 2)), None

    nr, nl = len(right), len(left)
    pts = np.vstack((right, left))
    is_left = np.r_[np.zeros(nr, bool), np.ones(nl, bool)]
    tri = Delaunay(pts)

    edges = np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)  # right index first
    cross = is_left[edges[:, 0]] != is_left[edges[:, 1]]
    lengths = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    edges = edges[cross & (lengths < max_edge)]

    # Order along the corridor. Between two walls the cross edges form a
    # "ladder": moving forward, the right-wall index goes up and the
    # left-wall index goes down. Sorting by that ladder position orders the
    # midpoints correctly even through hairpins, where distance-based
    # ordering breaks down.
    r_idx, l_idx = edges[:, 0], edges[:, 1] - nr
    ladder = r_idx / nr + (nl - 1 - l_idx) / nl
    mids = pts[edges[np.argsort(ladder, kind="stable")]].mean(axis=1)
    return mids, (pts, tri.simplices, is_left)


def _thin(points, spacing):
    """Keep points at least `spacing` apart along the (ordered) wall."""
    if len(points) == 0:
        return points
    keep = [0]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[keep[-1]]) >= spacing:
            keep.append(i)
    return points[keep]


# --------------------------------------------------------------------------- #
# 4. Order midpoints into a path ahead of the car
# --------------------------------------------------------------------------- #
def order_path(mids, horizon=6.0):
    """Trim the ladder-ordered midpoints to the stretch just ahead of the car.

    Starts at the midpoint nearest the car, stops at `horizon`, and drops
    any point that would make the path double back on itself.
    """
    if len(mids) == 0:
        return mids
    start = int(np.argmin(np.linalg.norm(mids, axis=1)))
    path = [mids[start]]
    for p in mids[start + 1:]:
        if np.linalg.norm(p) > horizon:
            break
        step = p - path[-1]
        if np.linalg.norm(step) < 0.05:
            continue
        if len(path) >= 2 and step @ (path[-1] - path[-2]) < 0.0:
            continue  # doubles back
        path.append(p)
    return np.array(path)


def smooth_path(path, ds=0.1, smoothing=0.02):
    """Fit a smoothing spline (as in DelaunayMidline.py) and resample every `ds` m.

    Returns (points [M,2], curvature [M]). Curvature comes from the spline
    derivatives, which is far less noisy than differencing raw midpoints.
    """
    from scipy.interpolate import splev, splprep

    if len(path) < 4:
        return path, np.zeros(len(path))
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    u = np.r_[0.0, np.cumsum(seg)]
    try:
        tck, _ = splprep(path.T, u=u, s=len(path) * smoothing**2, k=3)
    except (ValueError, TypeError):
        return path, np.zeros(len(path))
    t = np.arange(0.0, u[-1], ds)
    x, y = splev(t, tck)
    dx, dy = splev(t, tck, der=1)
    ddx, ddy = splev(t, tck, der=2)
    kappa = np.abs(dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
    return np.column_stack((x, y)), kappa


def speed_profile(path, kappa, v_max, a_lat=6.0, a_brake=6.0, v_end=3.0):
    """Speed at each path point from its curvature, with braking ahead of turns.

    v <= sqrt(a_lat / curvature) keeps lateral acceleration within grip;
    a backward pass limits deceleration to `a_brake` so the car starts
    slowing before a corner rather than in it. The last point is capped at
    `v_end`: the car never drives faster than it could slow down within the
    part of the track the lidar can actually see.
    """
    n = len(path)
    if n < 3:
        return np.full(n, min(v_max, 1.0))
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))
    v[-1] = min(v[-1], v_end)
    ds = np.r_[np.linalg.norm(np.diff(path, axis=0), axis=1), 0.0]
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * a_brake * ds[i]))
    return v


# --------------------------------------------------------------------------- #
# Full planning step
# --------------------------------------------------------------------------- #
@dataclass
class Plan:
    path_world: np.ndarray  # [M, 2] planned centre path in world frame
    left: np.ndarray  # car frame
    right: np.ndarray
    mids: np.ndarray
    tri: tuple | None
    path_car: np.ndarray
    speeds: np.ndarray  # target speed at each path point


def plan_from_scan(ranges, angles, max_range, pose, horizon, v_max):
    pts, valid = scan_to_points(ranges, angles, max_range)
    near = valid & (ranges < horizon + 2.0)  # only look just ahead
    left, right = split_walls(pts, near, ranges, angles)
    mids, tri = delaunay_midpoints(left, right)
    path_car, kappa = smooth_path(order_path(mids, horizon=horizon))
    speeds = speed_profile(path_car, kappa, v_max)
    return Plan(car_to_world(path_car, pose), left, right, mids, tri, path_car, speeds)


def car_to_world(p, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return p @ np.array([[c, s], [-s, c]]) + pose[:2]


# --------------------------------------------------------------------------- #
# 5. Pure pursuit on the latest plan
# --------------------------------------------------------------------------- #
def pure_pursuit(pose, path_world, speeds, lookahead, s_max, a_lat=6.0):
    """Steer toward the plan point `lookahead` metres away; pick a safe speed.

    Speed is the planned speed at the closest point, further capped by the
    curvature of the arc pure pursuit is about to drive. That catches the
    case where the path ahead is straight but the car is still turning to
    rejoin it. (A speed-scaled lookahead was tried and cut corners into the
    inner walls on this tight track, so the lookahead is fixed.)
    """
    if len(path_world) < 2:
        return np.array([0.0, 0.0])  # no plan: stop
    d = np.linalg.norm(path_world - pose[:2], axis=1)
    closest = int(np.argmin(d))
    ahead = np.flatnonzero((np.arange(len(d)) >= closest) & (d >= lookahead))
    if ahead.size:
        target = path_world[ahead[0]]
    else:  # extend the last segment past the end of the plan
        e = path_world[-1] - path_world[-2]
        target = path_world[-1] + lookahead * e / max(np.linalg.norm(e), 1e-6)
    dx, dy = target - pose[:2]
    local_y = -np.sin(pose[2]) * dx + np.cos(pose[2]) * dy
    kappa = 2.0 * local_y / max(dx * dx + dy * dy, 1e-6)  # pursuit arc curvature
    steer = float(np.clip(np.arctan(WHEELBASE * kappa), -s_max, s_max))
    v = min(speeds[closest], np.sqrt(a_lat / max(abs(kappa), 1e-6)))
    return np.array([steer, v])


# --------------------------------------------------------------------------- #
# Simulation loop
# --------------------------------------------------------------------------- #
def run(
    speed=4.0,
    lookahead=1.5,
    horizon=6.0,
    replan_every=4,
    num_beams=1080,
    seed=0,
    crash_clearance=0.2,
    finish_radius=1.0,
    leave_radius=10.0,
    max_distance=1000.0,
    max_time=300.0,
):
    """Drive one loop of the track and stop back near the start.

    The lap counts as complete once the car has first gone more than
    `leave_radius` metres from its start position and then comes back within
    `finish_radius` metres of it. `max_distance` and `max_time` (simulated
    seconds) are only safety stops in case the car never gets back, e.g. it
    turned around or stopped because it could not find a path.
    """
    # Collisions off: the env only checks car-car contact anyway, so wall
    # hits are detected from the lidar below. max_steps replaces the env's
    # default 90 s episode cap with `max_time`.
    env = make(
        "Spielberg_1_scan_nocollision_progress_velocity+steeringangle_1_v0",
        num_beams=num_beams,
        max_steps=int(max_time / 0.01),
    )
    p = env.params
    angles = beam_angles(p.num_beams, p.fov)
    step = jax.jit(env.step_env)

    key = jax.random.key(seed)
    key, reset_key = jax.random.split(key)
    _, state = env.reset(reset_key)

    start_xy = np.asarray(state.cartesian_states[0, [X, Y]])
    travelled, k = 0.0, 0
    traj, plans, plan_steps = [], [], []
    plan, crashed, min_clear = None, False, np.inf
    left_start, lap_done = False, False
    t0 = time.perf_counter()
    while travelled < max_distance and k < p.max_steps:
        x = np.asarray(state.cartesian_states[0])
        pose = x[[X, Y, YAW]]

        # Lap check: must leave the start area before returning counts.
        to_start = float(np.linalg.norm(pose[:2] - start_xy))
        if to_start > leave_radius:
            left_start = True
        elif left_start and to_start < finish_radius:
            lap_done = True
            break

        ranges = np.asarray(state.scans[0])
        min_clear = min(min_clear, ranges.min())
        if ranges.min() < crash_clearance:
            crashed = True
            break

        if k % replan_every == 0:
            new = plan_from_scan(ranges, angles, p.max_range, pose, horizon, speed)
            if len(new.path_world) >= 2 or plan is None:
                plan = new
            plans.append(plan)
            plan_steps.append(k)

        action = pure_pursuit(pose, plan.path_world, plan.speeds, lookahead, p.s_max)
        key, sk = jax.random.split(key)
        _, state, _, _, _ = step(sk, state, {"agent_0": jax.numpy.asarray(action)})
        new_xy = np.asarray(state.cartesian_states[0, :2])
        travelled += float(np.linalg.norm(new_xy - pose[:2]))
        traj.append(np.asarray(state.cartesian_states))
        k += 1

    wall = time.perf_counter() - t0
    return dict(
        env=env, traj=np.asarray(traj), plans=plans, plan_steps=plan_steps,
        travelled=travelled, steps=k, crashed=crashed, min_clear=min_clear,
        sim_time=k * p.timestep, wall_time=wall, lap_done=lap_done,
        start_xy=start_xy, end_gap=float(np.linalg.norm(pose[:2] - start_xy)),
        track_length=float(env.track.length),
    )


# --------------------------------------------------------------------------- #
# Output: dashboard + snapshot plot
# --------------------------------------------------------------------------- #
def _fixed(points, n):
    """Resample a polyline to exactly n points (renderer needs fixed shapes)."""
    if len(points) == 0:
        return np.zeros((n, 2))
    if len(points) == 1:
        return np.repeat(points, n, 0)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack((np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])))


def render(out, result, every=5):
    traj, plans, steps = result["traj"], result["plans"], result["plan_steps"]
    sel = list(range(0, len(plans), every))
    idx = [min(steps[i], len(traj) - 1) for i in sel]

    def overlay(name, label, color, pts_fn, n, width):
        arr = np.stack([_fixed(pts_fn(i), n) for i in sel])[:, None, None]
        return dict(id=name, label=label, type="paths", scope="playback",
                    points=arr, step_indices=idx, color=color, line_width=width, opacity=0.9)

    def world(i, attr):
        pose = traj[max(steps[i] - 1, 0), 0, [X, Y, YAW]] if steps[i] else traj[0, 0, [X, Y, YAW]]
        return car_to_world(getattr(plans[i], attr), pose) if len(getattr(plans[i], attr)) else np.zeros((0, 2))

    artifacts = {"overlays": [
        overlay("left", "left wall", "#f59e0b", lambda i: world(i, "left"), 120, 2.0),
        overlay("right", "right wall", "#2563eb", lambda i: world(i, "right"), 120, 2.0),
        overlay("plan", "Delaunay midline", "#dc2626", lambda i: plans[i].path_world, 40, 3.0),
    ]}
    return WebRenderer(result["env"]).render(
        traj[:, None], output_path=out, title="Lidar Delaunay planner", artifacts=artifacts
    )


def snapshot(out, plan):
    """Plot one planning cycle in the car frame."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    if plan.tri is not None:
        pts, simp, is_left = plan.tri
        ax.triplot(pts[:, 0], pts[:, 1], simp, color="#d1d5db", lw=0.6, label="Delaunay")
    ax.scatter(*plan.right.T, s=4, c="#2563eb", label="right wall")
    ax.scatter(*plan.left.T, s=4, c="#f59e0b", label="left wall")
    if len(plan.mids):
        ax.scatter(*plan.mids.T, s=10, c="#6b7280", label="L-R edge midpoints")
    ax.plot(*plan.path_car.T, c="#dc2626", lw=2.5, label="planned path")
    ax.arrow(0, 0, 0.6, 0, width=0.08, color="k")
    ax.set_aspect("equal")
    ax.set_xlabel("x forward [m]")
    ax.set_ylabel("y left [m]")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("One planning cycle (car frame)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--finish-radius", type=float, default=1.0,
                   help="Lap ends when back within this many metres of the start.")
    a.add_argument("--max-distance", type=float, default=1000.0,
                   help="Safety stop if the car never returns to the start [m].")
    a.add_argument("--speed", type=float, default=4.0, help="Cruise speed [m/s].")
    a.add_argument("--lookahead", type=float, default=1.5, help="Pure pursuit lookahead [m].")
    a.add_argument("--horizon", type=float, default=6.0, help="How far ahead to plan [m].")
    a.add_argument("--replan-every", type=int, default=4, help="Sim steps (0.01 s) between replans.")
    a.add_argument("--beams", type=int, default=1080, help="Lidar beams over 270 deg.")
    a.add_argument("--seed", type=int, default=0, help="Seed for the random spawn.")
    a.add_argument("--render-output", type=pathlib.Path, default=pathlib.Path("delaunay_planner.html"))
    a.add_argument("--snapshot", type=pathlib.Path, default=pathlib.Path("delaunay_snapshot.png"))
    a.add_argument("--no-render", action="store_true")
    args = a.parse_args()

    r = run(args.speed, args.lookahead, args.horizon, args.replan_every, args.beams,
            args.seed, finish_radius=args.finish_radius, max_distance=args.max_distance)
    v = r["traj"][:, 0, VEL]
    result = ("lap complete" if r["lap_done"] else
              "CRASHED into wall" if r["crashed"] else
              "stopped by safety limit (distance/time) without returning to start")
    print(f"result          : {result}")
    print(f"lap distance    : {r['travelled']:.1f} m (track centreline {r['track_length']:.1f} m)")
    print(f"lap time        : {r['sim_time']:.2f} s (sim)")
    print(f"gap to start    : {r['end_gap']:.2f} m")
    print(f"compute time    : {r['wall_time']:.1f} s ({r['steps']} steps, {len(r['plans'])} plans)")
    print(f"mean speed      : {v.mean():.2f} m/s")
    print(f"min wall clear. : {r['min_clear']:.2f} m (from car centre)")
    if not args.no_render:
        print(f"dashboard       : {pathlib.Path(render(args.render_output, r)).resolve()}")
        mid = r["plans"][len(r["plans"]) // 3]
        snapshot(args.snapshot, mid)
        print(f"snapshot        : {args.snapshot.resolve()}")


if __name__ == "__main__":
    main()
