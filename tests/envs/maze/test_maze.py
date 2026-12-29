"""Regression tests shared by the PointMaze and AntMaze environments."""

import pickle

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@pytest.mark.parametrize(
    "env_id, scale",
    [
        ("PointMaze_UMaze-v3", 1),
        ("AntMaze_UMaze-v3", 4),
        ("AntMaze_UMaze-v4", 4),
        ("AntMaze_UMaze-v5", 4),
    ],
)
def test_zero_position_noise(env_id, scale):
    """Check that disabling noise places both positions at the specified cell centers."""
    with gym.spec(env_id).make(position_noise_range=0.0) as env:
        obs, _ = env.reset(seed=42, options={"reset_cell": [1, 1], "goal_cell": [3, 3]})
        np.testing.assert_array_equal(obs["achieved_goal"], [-scale, scale])
        np.testing.assert_array_equal(obs["desired_goal"], [scale, -scale])

        with pickle.loads(pickle.dumps(env.unwrapped)) as restored:
            assert restored.position_noise_range == 0.0
