import copy
import pickle

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@pytest.mark.parametrize("task", ["Door", "Hammer", "Pen", "Relocate"])
@pytest.mark.parametrize(
    "copy_env",
    [lambda env: pickle.loads(pickle.dumps(env)), copy.deepcopy],
    ids=["pickle", "deepcopy"],
)
def test_copy_keeps_sparse_reward_type(task, copy_env):
    """Check that pickled and deep-copied sparse environments keep the sparse reward."""
    env = gym.make(f"AdroitHand{task}Sparse-v2", disable_env_checker=True).unwrapped
    copied_env = copy_env(env)

    try:
        assert env.sparse_reward
        assert copied_env.sparse_reward

        action = np.zeros_like(env.action_space.low)
        env.reset(seed=123)
        copied_env.reset(seed=123)
        _, reward, _, _, _ = env.step(action)
        _, copied_reward, _, _, _ = copied_env.step(action)

        assert copied_reward == reward
    finally:
        env.close()
        copied_env.close()
