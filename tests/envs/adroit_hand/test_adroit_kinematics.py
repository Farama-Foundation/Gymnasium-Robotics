import gymnasium as gym
import mujoco
import numpy as np
import pytest

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@pytest.mark.parametrize("task", ["Door", "Hammer", "Pen", "Relocate"])
@pytest.mark.parametrize("suffix", ["", "Sparse"])
def test_step_uses_post_integration_poses(task, suffix):
    """Check body and site poses against the joint positions returned by step."""
    env = gym.make(f"AdroitHand{task}{suffix}-v2")
    try:
        env.reset(seed=1)
        env.step(np.zeros_like(env.action_space.low))
        model, data = env.unwrapped.model, env.unwrapped.data
        expected = mujoco.MjData(model)
        expected.qpos[:] = data.qpos
        mujoco.mj_forward(model, expected)

        np.testing.assert_allclose(data.xpos, expected.xpos, atol=1e-12)
        np.testing.assert_allclose(data.xquat, expected.xquat, atol=1e-12)
        np.testing.assert_allclose(data.site_xpos, expected.site_xpos, atol=1e-12)
    finally:
        env.close()
