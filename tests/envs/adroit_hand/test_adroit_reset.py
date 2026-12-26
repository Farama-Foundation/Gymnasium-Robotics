import gymnasium as gym
import numpy as np
import pytest

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@pytest.mark.parametrize(
    "env_id, position_key",
    [
        ("AdroitHandHammer-v2", "board_pos"),
        ("AdroitHandRelocate-v2", "obj_pos"),
    ],
)
def test_reset_after_custom_body_position(env_id, position_key):
    """A custom starting position should only apply to the requested episode."""
    env = gym.make(env_id)

    try:
        expected_obs, _ = env.reset(seed=123)
        state = env.unwrapped.get_env_state()
        custom_pos = np.array([0.02, -0.03, 0.2])
        state[position_key] = custom_pos
        env.reset(options={"initial_state_dict": state})
        np.testing.assert_allclose(
            env.unwrapped.get_env_state()[position_key], custom_pos
        )

        obs, _ = env.reset(seed=123)
        np.testing.assert_array_equal(obs, expected_obs)
    finally:
        env.close()
