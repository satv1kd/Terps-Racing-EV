"""Drive a single F1TENTH car in a straight line, ignoring the track.

Pipeline (the same shape later planners will plug into):

    planner     -> waypoints  (here: a straight line from the start pose)
    controller  -> [steering_angle, target_speed]  (pure pursuit + speed profile)
    simulator   -> f1tenth_gym_jax env with collisions off, so walls are ignored

Run from the repo root with the project venv:

    .venv\\Scripts\\python.exe planning\\straight_line.py
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from f1tenth_gym_jax import make
from f1tenth_gym_jax.envs.rendering import WebRenderer

# Single-track ("st") model state layout used by the env.
X, Y, STEER, VEL, YAW = 0, 1, 2, 3, 4
WHEELBASE = 0.15875 + 0.17145  # lf + lr from Param


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
def plan_straight_line(start_pose, length: float, spacing: float = 0.1) -> jnp.ndarray:
    """Waypoints [N, 2] along the start heading, from the start position."""
    x0, y0, yaw0 = start_pose
    s = jnp.arange(0.0, length + spacing, spacing)
    return jnp.stack((x0 + s * jnp.cos(yaw0), y0 + s * jnp.sin(yaw0)), axis=-1)


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #
def pure_pursuit(state, waypoints, lookahead: float, cruise_speed: float, s_max: float):
    """Return [steering_angle, target_speed] to track `waypoints`.

    Picks the first waypoint at least `lookahead` ahead of the closest one,
    steers toward it with the pure-pursuit law, and ramps speed to zero near
    the end of the path so the car stops at the goal.
    """
    pos = state[jnp.array([X, Y])]
    yaw = state[YAW]

    d = jnp.linalg.norm(waypoints - pos, axis=1)
    closest = jnp.argmin(d)
    idx = jnp.arange(waypoints.shape[0])
    ahead = (idx >= closest) & (d >= lookahead)
    # Past the end of the path, extend the final segment so the lookahead
    # point never collapses onto the car (which would blow up the steering).
    end_dir = waypoints[-1] - waypoints[-2]
    end_dir = end_dir / jnp.linalg.norm(end_dir)
    extended = waypoints[-1] + lookahead * end_dir
    target = jnp.where(jnp.any(ahead), waypoints[jnp.argmax(ahead)], extended)

    # Lateral offset of target in the car frame.
    dx, dy = target - pos
    local_y = -jnp.sin(yaw) * dx + jnp.cos(yaw) * dy
    ld = jnp.maximum(jnp.hypot(dx, dy), 1e-3)
    steer = jnp.arctan(2.0 * WHEELBASE * local_y / ld**2)
    steer = jnp.clip(steer, -s_max, s_max)

    # Slow down over the last few metres; stop at the goal.
    dist_to_goal = jnp.linalg.norm(waypoints[-1] - pos)
    speed = jnp.clip(dist_to_goal * 1.5, 0.0, cruise_speed)
    return jnp.array([steer, speed])


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def run(
    length: float = 20.0,
    speed: float = 3.0,
    lookahead: float = 1.0,
    seconds: float = 15.0,
    seed: int = 0,
    start_pose: tuple[float, float, float] | None = None,
):
    timestep_ratio = 1  # 0.01 s per control step
    num_steps = int(seconds / 0.01)
    env = make(
        "Spielberg_1_noscan_nocollision_progress_velocity+steeringangle_"
        f"{timestep_ratio}_{num_steps}_v0"
    )

    key = jax.random.key(seed)
    _, state = env.reset(key)
    if start_pose is not None:
        # Override the random on-track spawn with a user pose.
        cart = state.cartesian_states.at[0, jnp.array([X, Y, YAW])].set(
            jnp.asarray(start_pose)
        )
        state = state.replace(cartesian_states=cart, last_cartesian_states=cart)
    start = state.cartesian_states[0, jnp.array([X, Y, YAW])]

    waypoints = plan_straight_line(start, length)
    s_max = env.params.s_max

    @jax.jit
    def rollout(state, key):
        def body(carry, _):
            state, key = carry
            key, step_key = jax.random.split(key)
            action = pure_pursuit(
                state.cartesian_states[0], waypoints, lookahead, speed, s_max
            )
            # step_env (not step) so the episode does not auto-reset at the end.
            _, state, _, _, _ = env.step_env(step_key, state, {"agent_0": action})
            return (state, key), (state.cartesian_states, action)

        _, (traj, actions) = jax.lax.scan(body, (state, key), None, length=num_steps)
        return traj, actions

    traj, actions = rollout(state, key)
    return env, np.asarray(start), np.asarray(waypoints), np.asarray(traj), np.asarray(actions)


def report(start, waypoints, traj, actions):
    xy = traj[:, 0, [X, Y]]
    p0, p1 = waypoints[0], waypoints[-1]
    direction = (p1 - p0) / np.linalg.norm(p1 - p0)
    normal = np.array([-direction[1], direction[0]])
    cross_track = (xy - p0) @ normal
    along = (xy - p0) @ direction
    yaw_err = np.angle(np.exp(1j * (traj[:, 0, YAW] - start[2])))

    print(f"start pose        : x={start[0]:.2f} y={start[1]:.2f} yaw={start[2]:.3f} rad")
    print(f"planned length    : {np.linalg.norm(p1 - p0):.2f} m")
    print(f"distance travelled: {along[-1]:.2f} m along the line")
    print(f"final speed       : {traj[-1, 0, VEL]:.3f} m/s")
    print(f"peak speed        : {traj[:, 0, VEL].max():.2f} m/s")
    print(f"max |cross-track| : {np.abs(cross_track).max() * 100:.3f} cm")
    print(f"max |heading err| : {np.degrees(np.abs(yaw_err).max()):.4f} deg")
    print(f"max |steer cmd|   : {np.degrees(np.abs(actions[:, 0]).max()):.4f} deg")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--length", type=float, default=20.0, help="Line length [m].")
    p.add_argument("--speed", type=float, default=3.0, help="Cruise speed [m/s].")
    p.add_argument("--lookahead", type=float, default=1.0, help="Pure pursuit lookahead [m].")
    p.add_argument("--seconds", type=float, default=15.0, help="Sim duration [s].")
    p.add_argument("--seed", type=int, default=0, help="Seed for the random spawn.")
    p.add_argument(
        "--start", type=float, nargs=3, metavar=("X", "Y", "YAW"), default=None,
        help="Explicit start pose; default is a random on-track spawn.",
    )
    p.add_argument(
        "--render-output", type=pathlib.Path,
        default=pathlib.Path("straight_line.html"), help="HTML dashboard path.",
    )
    p.add_argument("--no-render", action="store_true")
    args = p.parse_args()

    env, start, waypoints, traj, actions = run(
        args.length, args.speed, args.lookahead, args.seconds, args.seed,
        tuple(args.start) if args.start else None,
    )
    report(start, waypoints, traj, actions)

    if not args.no_render:
        artifacts = {
            "overlays": [{
                "id": "plan", "label": "planned line", "type": "paths",
                "scope": "both",
                # shape: (steps=1, envs=1, agents=1, points, 2)
                "points": waypoints[None, None, None],
                "step_indices": [0],
                "color": "#16a34a", "line_width": 2.5, "opacity": 0.9,
            }]
        }
        out = WebRenderer(env).render(
            traj[:, None], output_path=args.render_output,
            title="Straight line", artifacts=artifacts,
        )
        print(f"dashboard         : {pathlib.Path(out).resolve()}")


if __name__ == "__main__":
    main()
