import jax
import jax.numpy as jnp

from f1tenth_gym_jax import make
from f1tenth_gym_jax.envs.rendering import WebRenderer

env = make("Spielberg_1_noscan_nocollision_progress_acceleration+steeringvelocity_1_100_v0")
key = jax.random.key(0)
obs, state = env.reset(key)

actions = {"agent_0": jnp.array([0.0, 1.0])}  # [steering_velocity, acceleration]
key, step_key = jax.random.split(key)
obs, state, rewards, dones, infos = env.step(step_key, state, actions)