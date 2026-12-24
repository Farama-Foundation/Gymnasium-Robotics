import pickle

import gymnasium as gym
import numpy as np
import pytest

import gymnasium_robotics
from gymnasium_robotics.envs.franka_kitchen.kitchen_env import (
    BONUS_THRESH,
    OBS_ELEMENT_GOALS,
)

gym.register_envs(gymnasium_robotics)
DEG10 = np.deg2rad(10.0)
TOLERANCES = {
    "bottom burner": [DEG10, 0.006],
    "top burner": [DEG10, 0.006],
    "slide cabinet": [0.03],
    "hinge cabinet": [DEG10, DEG10],
    "microwave": [DEG10],
}


def _completed(env, task, achieved):
    goals = {name: np.zeros_like(goal) for name, goal in OBS_ELEMENT_GOALS.items()}
    goals[task] = np.asarray(achieved, dtype=np.float64)
    env.compute_reward(goals, OBS_ELEMENT_GOALS, {})
    return task in env.step_task_completions


def test_default_and_unlisted_tasks_keep_legacy_norm_check():
    env = gym.make("FrankaKitchen-v1", goal_tolerance=None).unwrapped
    assert env.goal_tolerance is None
    assert BONUS_THRESH == 0.3
    for task, achieved, expected in [
        ("slide cabinet", [0.08], True),  # legacy credits > 0.07 m
        ("microwave", [-1.06], False),  # legacy upper cutoff
        ("bottom burner", [-1.57, -0.009], False),  # fully turned fails
    ]:
        assert _completed(env, task, achieved) is expected, (task, achieved)
    env.close()

    custom_env = gym.make("FrankaKitchen-v1", goal_tolerance={"slide cabinet": [0.05]})
    custom = custom_env.unwrapped
    try:
        assert _completed(custom, "slide cabinet", [0.31]) is False
        assert _completed(custom, "slide cabinet", [0.33]) is True
        # microwave and kettle are not listed -> legacy 0.3 Euclidean norm
        assert _completed(custom, "microwave", [-1.06]) is False
        assert _completed(custom, "kettle", OBS_ELEMENT_GOALS["kettle"]) is True
    finally:
        custom_env.close()


def test_opt_in_tolerances_are_unit_aware_and_one_sided():
    env = gym.make("FrankaKitchen-v1", goal_tolerance=TOLERANCES).unwrapped
    try:
        cases = [
            # Burner valve travel is 9 mm: coupled -0.00506 m passes, 0.0 fails.
            ("bottom burner", [-0.88, -0.00506], True),
            ("bottom burner", [-0.88, 0.0], False),
            ("bottom burner", [-1.57, -0.009], True),
            ("top burner", [-0.92, -0.00529], True),
            ("top burner", [-0.92, 0.0], False),
            # slide cabinet goal 0.37 m with 3 cm -> credited from 0.34 m.
            ("slide cabinet", [0.08], False),
            ("slide cabinet", [0.33], False),
            ("slide cabinet", [0.345], True),
            ("slide cabinet", [0.44], True),
            # microwave goal -0.75 rad with 10 deg, stays complete when wider.
            ("microwave", [-0.50], False),
            ("microwave", [-0.59], True),
            ("microwave", [-2.094], True),
            # hinge cabinet goal [0.0, 1.45]: zero component is a symmetric band.
            ("hinge cabinet", [0.0, 1.25], False),
            ("hinge cabinet", [-0.2, 1.45], False),
            ("hinge cabinet", [-0.1, 1.45], True),
            ("hinge cabinet", [0.0, 1.30], True),
        ]
        for task, achieved, expected in cases:
            assert _completed(env, task, achieved) is expected, (task, achieved)
    finally:
        env.close()


@pytest.mark.parametrize(
    "goal_tolerance, error, match",
    [
        (0.03, TypeError, "must be a mapping"),
        ({"not a task": [0.1]}, ValueError, "Unknown task"),
        ({"slide cabinet": 0.03}, ValueError, "1D array"),
        ({"bottom burner": [DEG10]}, ValueError, "1D array"),
        ({"slide cabinet": [0.0]}, ValueError, "strictly positive"),
        ({"kettle": [0.1] * 7}, ValueError, "kettle"),
    ],
)
def test_invalid_goal_tolerance_is_rejected(goal_tolerance, error, match):
    with pytest.raises(error, match=match):
        gym.make("FrankaKitchen-v1", goal_tolerance=goal_tolerance)


def test_ezpickle_preserves_goal_tolerance():
    env = gym.make("FrankaKitchen-v1", goal_tolerance=TOLERANCES)
    restored = pickle.loads(pickle.dumps(env))
    try:
        assert set(restored.unwrapped.goal_tolerance) == set(TOLERANCES)
        for task, expected in TOLERANCES.items():
            np.testing.assert_allclose(
                restored.unwrapped.goal_tolerance[task], expected
            )
        assert _completed(restored.unwrapped, "slide cabinet", [0.08]) is False
        assert _completed(restored.unwrapped, "microwave", [-2.094]) is True
    finally:
        env.close()
        restored.close()
