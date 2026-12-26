---
hide-toc: true
firstpage:
lastpage:
---

```{toctree}
:hidden:
:titlesonly:
:caption: Introduction
content/installation
content/multi-goal_api
```

```{toctree}
:hidden:
:caption: Environments
envs/fetch/index
envs/shadow_dexterous_hand/index
envs/maze/index
envs/adroit_hand/index
envs/franka_kitchen/index
envs/MaMuJoCo/index
```

```{toctree}
:hidden:
:caption: Development

release_notes/index
GitHub <https://github.com/Farama-Foundation/Gymnasium-Robotics>
Contribute to the Docs <https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```

```{project-logo} _static/img/robotics-text-transparent.png
:alt: Gymnasium-Robotics Logo
:class: farama-black-logo-invert
```

```{project-heading}
Robotics simulation environments for reinforcement learning.
```

```{figure} _static/videos/fetch/pick_and_place.gif
   :alt: Fetch Pick And Place
   :width: 500
   :height: 500
```

Gymnasium-Robotics provides simulated robotics tasks that use the [Gymnasium](https://gymnasium.farama.org/) API. The environments run with the [MuJoCo](https://mujoco.org/) physics engine and the maintained [MuJoCo Python bindings](https://mujoco.readthedocs.io/en/latest/python.html).

The creation and interaction with the robotic environments follow the Gymnasium interface:

```{code-block} python

import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

env = gym.make("FetchPickAndPlace-v4", render_mode="human")
observation, info = env.reset(seed=42)
for _ in range(1000):
   action = env.action_space.sample()  # Replace with your policy.
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()
env.close()
```
