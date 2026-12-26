[![Python](https://img.shields.io/pypi/pyversions/gymnasium-robotics.svg)](https://pypi.org/project/gymnasium-robotics/)
[![PyPI version](https://img.shields.io/pypi/v/gymnasium-robotics.svg)](https://pypi.org/project/gymnasium-robotics/)
[![Tests](https://img.shields.io/github/actions/workflow/status/Farama-Foundation/Gymnasium-Robotics/build.yml?branch=main&label=tests)](https://github.com/Farama-Foundation/Gymnasium-Robotics/actions/workflows/build.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
  <a href="https://robotics.farama.org/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/_static/img/robotics-text-transparent-white.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/_static/img/robotics-text-transparent.png">
      <img alt="Gymnasium-Robotics" src="https://raw.githubusercontent.com/Farama-Foundation/Gymnasium-Robotics/main/docs/_static/img/robotics-text-transparent.png" width="500px">
    </picture>
  </a>
</p>

Gymnasium-Robotics provides [Gymnasium](https://gymnasium.farama.org/) environments for robotic manipulation, navigation, and control. The simulations use [MuJoCo](https://mujoco.org/) and its [Python bindings](https://mujoco.readthedocs.io/en/latest/python.html).

[Documentation](https://robotics.farama.org/) · [PyPI](https://pypi.org/project/gymnasium-robotics/) · [Contribute to docs](docs/README.md) · [Issues](https://github.com/Farama-Foundation/Gymnasium-Robotics/issues) · [Farama Discord](https://discord.gg/PfR7a79FpQ)

## Installation

To install the Gymnasium-Robotics environments use `pip install gymnasium-robotics`

The `mujoco` Python package includes the MuJoCo engine, so current environments do not require a separate engine installation.

Note that the latest environment versions use the `mujoco` Python bindings maintained by the MuJoCo team. If you wish to use the old versions of the environments that depend on [mujoco-py](https://github.com/openai/mujoco-py), please install this library with `pip install "gymnasium-robotics[mujoco-py]"`

We support and test for Linux and macOS. We will accept PRs related to Windows, but do not officially support it.

## Environments

`Gymnasium-Robotics` includes the following groups of environments:

* [Fetch](https://robotics.farama.org/envs/fetch/) - A collection of environments with a 7-DoF robot arm that has to perform manipulation tasks such as Reach, Push, Slide or Pick and Place.
* [Shadow Dexterous Hand](https://robotics.farama.org/envs/shadow_dexterous_hand/) - A collection of environments with a 24-DoF anthropomorphic robotic hand that has to perform object manipulation tasks with a cube, egg-object, or pen. There are variations of these environments that also include data from 92 touch sensors in the observation space.
* [MaMuJoCo](https://robotics.farama.org/envs/MaMuJoCo/) - A collection of multi agent factorizations of the [Gymnasium/MuJoCo](https://gymnasium.farama.org/environments/mujoco/) environments and a framework for factorizing robotic environments, uses the [pettingzoo.ParallelEnv](https://pettingzoo.farama.org/api/parallel/) API.

The [D4RL](https://github.com/Farama-Foundation/D4RL) environments are now available. These environments have been refactored and may not have the same action/observation spaces as the original, please read their documentation:

* [Maze Environments](https://robotics.farama.org/envs/maze/) - An agent has to navigate through a maze to reach a specific goal position. Two different agents can be used: a 2-DoF force-controlled ball, or the classic `Ant` agent from the [Gymnasium MuJoCo environments](https://gymnasium.farama.org/environments/mujoco/ant/). The environment can be initialized with a variety of maze shapes with increasing levels of difficulty.
* [Adroit Arm](https://robotics.farama.org/envs/adroit_hand/) - A collection of environments that use the Shadow Dexterous Hand with additional degrees of freedom for the arm movement.
The different tasks involve hammering a nail, opening a door, twirling a pen, or picking up and moving a ball.
* [Franka Kitchen](https://robotics.farama.org/envs/franka_kitchen/) - Multitask environment in which a 9-DoF Franka robot is placed in a kitchen containing several common household items. The goal of each task is to interact with the items in order to reach a desired goal configuration.

**WIP**: generate new `D4RL` environment datasets with [Minari](https://github.com/Farama-Foundation/Minari).

## Multi-goal API

The goal-conditioned environments use an extension of the core Gymnasium API by inheriting from the [GoalEnv](https://robotics.farama.org/content/multi-goal_api/) class. Their dictionary observations include three keys:

* `observation` - The actual observation of the environment
* `desired_goal` - The goal that the agent has to achieve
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

The `GoalEnv` class can also be used for custom environments.

For [MaMuJoCo](https://robotics.farama.org/envs/MaMuJoCo/), use PettingZoo 1.27 or later. Choose `"parallel"` for simultaneous actions or `"aec"` for one agent at a time.

On Python 3.15, install the [pinned PettingZoo revision](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/main/requirements-pettingzoo.txt)
with `pip install -r requirements-pettingzoo.txt` from the repository root
until a compatible release is available on PyPI. Single-agent environments
do not require this extra step.

```python
import gymnasium_robotics
import pettingzoo

env = pettingzoo.make(
    "parallel", "gymnasium_robotics/mamujoco-v1", scenario="Ant", agent_conf="2x4"
)
observations, infos = env.reset(seed=42)
env.close()
```

## Project Maintainer
[Kallinteris Andreas](https://github.com/Kallinteris-Andreas)

Maintenance for this project is also contributed by the broader Farama team: [farama.org/team](https://farama.org/team).

## Citation

If you use this in your research, please cite:
```
@software{gymnasium_robotics2023github,
  author = {Rodrigo de Lazcano and Kallinteris Andreas and Jun Jet Tai and Seungjae Ryan Lee and Jordan Terry},
  title = {Gymnasium Robotics},
  url = {http://github.com/Farama-Foundation/Gymnasium-Robotics},
  version = {1.4.0},
  year = {2024},
}
```
