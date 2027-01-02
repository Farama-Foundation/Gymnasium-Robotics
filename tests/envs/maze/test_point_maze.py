import gymnasium as gym
import numpy as np
import pytest

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


def test_reset():
    """Check that PointMaze does not reset into a success state."""
    env = gym.make("PointMaze_UMaze-v3", continuing_task=True)

    for _ in range(1000):
        obs, info = env.reset()
        assert not info["success"]
        dist = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
        assert dist > 0.45, f"dist={dist} < 0.45"


def test_reset_cell():
    """Check that passing the reset_cell location ensures that the agent resets in the right cell."""
    map = [
        [1, 1, 1, 1],
        [1, "r", "r", 1],
        [1, "r", "g", 1],
        [1, 1, 1, 1],
    ]
    env = gym.make("PointMaze_UMaze-v3", maze_map=map)
    obs = env.reset(options={"reset_cell": [1, 2]}, seed=42)[0]
    desired_obs = np.array([0.67929896, 0.59868401, 0, 0])
    np.testing.assert_almost_equal(desired_obs, obs["observation"], decimal=4)


@pytest.mark.parametrize("reset_cell", [[1, 1], [1, 2], [2, 1]])
def test_reset_cell_without_goal_cell(reset_cell):
    """Check that a random goal is not placed on the agent when only reset_cell is given."""
    map = [
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        [1, 0, 1, 1],
        [1, 1, 1, 1],
    ]
    env = gym.make("PointMaze_UMaze-v3", maze_map=map, continuing_task=False)
    maze = env.unwrapped.maze
    goal_cells = set()

    for seed in range(100):
        obs, info = env.reset(options={"reset_cell": reset_cell}, seed=seed)
        assert not info["success"]
        start = maze.cell_xy_to_rowcol(obs["achieved_goal"])
        np.testing.assert_array_equal(start, reset_cell)
        goal_cells.add(tuple(maze.cell_xy_to_rowcol(obs["desired_goal"]).tolist()))

    # Every other empty cell is still used as a goal
    assert goal_cells == {(1, 1), (1, 2), (2, 1)} - {tuple(reset_cell)}


def test_reset_cell_on_the_only_goal():
    """Check that reset_cell can still be the only goal location of the maze."""
    map = [
        [1, 1, 1, 1],
        [1, "g", "r", 1],
        [1, 1, 1, 1],
    ]
    env = gym.make("PointMaze_UMaze-v3", maze_map=map)
    obs, _ = env.reset(options={"reset_cell": [1, 1]}, seed=42)
    goal_cell = env.unwrapped.maze.cell_xy_to_rowcol(obs["desired_goal"])
    np.testing.assert_array_equal(goal_cell, [1, 1])


def test_goal_cell():
    """Check that passing the goal_cell location ensures that the goal spawns in the right cell."""
    map = [
        [1, 1, 1, 1],
        [1, "r", "g", 1],
        [1, "g", "g", 1],
        [1, 1, 1, 1],
    ]
    env = gym.make("PointMaze_UMaze-v3", maze_map=map)
    obs = env.reset(options={"goal_cell": [2, 1]}, seed=42)[0]
    desired_goal = np.array([-0.36302198, -0.53056078])
    np.testing.assert_almost_equal(desired_goal, obs["desired_goal"], decimal=4)
