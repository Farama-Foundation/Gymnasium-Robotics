import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.mujoco import ant_v5

import gymnasium_robotics

gym.register_envs(gymnasium_robotics)


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_reset(version):
    """Check that AntMaze does not reset into a success state."""
    env = gym.make(f"AntMaze_UMaze-{version}", continuing_task=True)

    for _ in range(1000):
        obs, info = env.reset()
        assert not info["success"]
        dist = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
        assert dist > 0.45, f"dist={dist} < 0.45"


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_temp_xml_file_lifecycle(version):
    """Check that the generated maze XML file is cleaned up when the environment closes."""
    env = gym.make(f"AntMaze_UMaze-{version}")

    try:
        unwrapped_env = env.unwrapped
        temp_xml_path = Path(unwrapped_env.tmp_xml_file_path)
        temp_dir = temp_xml_path.parent

        assert temp_xml_path.exists()
        assert temp_dir.exists()
    finally:
        env.close()

    assert not temp_xml_path.exists()
    assert not temp_dir.exists()


def test_pickle_keeps_custom_xml_file(tmp_path):
    """Check that a pickled AntMaze-v5 environment is rebuilt from the custom robot model."""
    ant_xml = (Path(ant_v5.__file__).parent / "assets" / "ant.xml").read_text()
    assert 'timestep="0.01"' in ant_xml
    xml_file = tmp_path / "ant.xml"
    xml_file.write_text(ant_xml.replace('timestep="0.01"', 'timestep="0.02"'))

    env = gym.make("AntMaze_UMaze-v5", xml_file=str(xml_file)).unwrapped
    pickled_env = pickle.loads(pickle.dumps(env))

    try:
        assert env.model.opt.timestep == 0.02
        assert pickled_env.model.opt.timestep == 0.02
    finally:
        env.close()
        pickled_env.close()
