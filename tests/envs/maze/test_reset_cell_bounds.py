import gymnasium as gym
import numpy as np
import pytest

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@pytest.mark.filterwarnings(
    "ignore:.*AntMaze_UMaze-v[34] is out of date:DeprecationWarning"
)
@pytest.mark.parametrize(
    "env_id",
    ["PointMaze_UMaze-v3", "AntMaze_UMaze-v3", "AntMaze_UMaze-v4", "AntMaze_UMaze-v5"],
)
@pytest.mark.parametrize("option", ["goal_cell", "reset_cell"])
@pytest.mark.parametrize("cell", [[-1, 1], [1, -1], [3, 1], [1, 4]])
def test_reset_rejects_outside_maze_cells(env_id, option, cell):
    """Explicit reset cells must be zero-based coordinates within the map."""
    maze_map = [
        [1, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ]
    options = {"goal_cell": [1, 1], "reset_cell": [2, 2]}
    options[option] = np.asarray(cell)
    with gym.make(env_id, maze_map=maze_map) as env:
        with pytest.raises(ValueError, match=option):
            env.reset(seed=42, options=options)
