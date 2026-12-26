---
firstpage:
lastpage:
title: Multi-goal API
---

## Multi-goal API

The robotic environments use an extension of the core Gymnasium API by inheriting from [GoalEnv](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/main/gymnasium_robotics/core.py) class. The new API forces the environments to have a dictionary observation space that contains 3 keys:

* `observation` - The actual observation of the environment
* `desired_goal` - The goal that the agent has to achieved
* `achieved_goal` - The goal that the agent has currently achieved instead. The objective of the environments is for this value to be close to `desired_goal`

This API also exposes the function of the reward, as well as the terminated and truncated signals to re-compute their values with different goals. This functionality is useful for algorithms that use Hindsight Experience Replay (HER).

The following example demonstrates how the exposed reward, terminated, and truncated functions
can be used to re-compute the values with substituted goals. The info dictionary can be used to store
additional information that may be necessary to re-compute the reward, but that is independent of the
goal, e.g. state derived from the simulation.

```python
import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchReach-v4")
env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

# The goal methods belong to the base environment, not to the wrappers added by `gym.make`
goal_env = env.unwrapped

# The following always has to hold:
assert reward == goal_env.compute_reward(obs["achieved_goal"], obs["desired_goal"], info)
assert terminated == goal_env.compute_terminated(obs["achieved_goal"], obs["desired_goal"], info)

# This also holds until the `TimeLimit` wrapper truncates the episode at `max_episode_steps`:
assert truncated == goal_env.compute_truncated(obs["achieved_goal"], obs["desired_goal"], info)

# However goals can also be substituted:
substitute_goal = obs["achieved_goal"].copy()
substitute_reward = goal_env.compute_reward(obs["achieved_goal"], substitute_goal, info)
substitute_terminated = goal_env.compute_terminated(obs["achieved_goal"], substitute_goal, info)
substitute_truncated = goal_env.compute_truncated(obs["achieved_goal"], substitute_goal, info)
```

### GoalEnv

The `GoalEnv` class can also be used for custom environments.

```{eval-rst}
.. autoclass:: gymnasium_robotics.core.GoalEnv
```

#### Methods
```{eval-rst}
.. autofunction:: gymnasium_robotics.core.GoalEnv.compute_reward
.. autofunction:: gymnasium_robotics.core.GoalEnv.compute_terminated
.. autofunction:: gymnasium_robotics.core.GoalEnv.compute_truncated
```
