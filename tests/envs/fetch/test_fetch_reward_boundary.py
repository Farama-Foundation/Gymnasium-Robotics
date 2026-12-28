import gymnasium as gym
import numpy as np

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


def test_sparse_reward_rejects_goal_at_distance_threshold():
    """Fetch goals are reached only when their distance is below the threshold."""
    env = gym.make("FetchReach-v4")
    unwrapped_env = env.unwrapped
    achieved_goal = np.zeros(3)
    desired_goal = np.array([unwrapped_env.distance_threshold, 0.0, 0.0])

    try:
        assert unwrapped_env._is_success(achieved_goal, desired_goal) == 0.0
        assert unwrapped_env.compute_reward(achieved_goal, desired_goal, {}) == -1.0
    finally:
        env.close()
