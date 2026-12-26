from pathlib import Path

import gymnasium as gym
import imageio
import mujoco
import numpy as np
import pytest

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


@pytest.mark.parametrize(
    "robot_dir, compiler, prefix",
    [
        (".", 'meshdir="assets" texturedir="assets"', ""),
        (".", 'assetdir="assets"', ""),
        (".", 'assetdir="assets" strippath="true"', "other/"),
        (".", "", "assets/"),
        ("robot", "", "assets/"),
    ],
)
def test_xml_file_with_relative_paths(tmp_path, robot_dir, compiler, prefix):
    """Check that a robot model made of several files can be loaded, as it can with `Ant-v5`."""
    robot_path = tmp_path / robot_dir
    (robot_path / "assets").mkdir(parents=True)
    (robot_path / "assets" / "torso.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
    )
    imageio.imwrite(
        robot_path / "assets" / "skin.png", np.full((2, 2, 3), 7, dtype=np.uint8)
    )
    (robot_path / "leg.xml").write_text(
        """<mujocoinclude>
          <body name="leg">
            <joint name="hip" range="-1 1" limited="true"/>
            <geom size="0.1"/>
          </body>
        </mujocoinclude>"""
    )
    (robot_path / "actuator.xml").write_text(
        """<mujocoinclude>
          <actuator>
            <motor joint="hip" ctrlrange="-1 1" ctrllimited="true"/>
          </actuator>
        </mujocoinclude>"""
    )
    (robot_path / "robot.xml").write_text(
        f"""<mujoco>
          <compiler angle="radian" {compiler}/>
          <asset>
            <mesh name="torso" file="{prefix}torso.obj"/>
            <texture name="skin" type="2d" file="{prefix}skin.png"/>
          </asset>
          <worldbody>
            <body name="torso">
              <freejoint/>
              <geom type="mesh" mesh="torso"/>
              <include file="leg.xml"/>
            </body>
          </worldbody>
          <include file="actuator.xml"/>
        </mujoco>"""
    )
    scene_path = tmp_path / "scene.xml"
    scene_path.write_text(f'<mujoco><include file="{robot_dir}/robot.xml"/></mujoco>')

    env = gym.make("AntMaze_UMaze-v5", xml_file=str(scene_path))
    try:
        env.reset(seed=0)
        env.step(env.action_space.sample())

        model = env.unwrapped.model
        robot_model = mujoco.MjModel.from_xml_path(str(scene_path))
        assert model.nbody == robot_model.nbody
        assert model.nu == robot_model.nu == 1
        assert model.ngeom > robot_model.ngeom, "the maze walls are missing"
        assert model.ntex == robot_model.ntex == 1
        np.testing.assert_array_equal(model.mesh_vert, robot_model.mesh_vert)
        np.testing.assert_array_equal(model.body_mass, robot_model.body_mass)
        np.testing.assert_array_equal(model.jnt_range, robot_model.jnt_range)
    finally:
        env.close()


def test_xml_file_with_sub_model(tmp_path):
    """Check that a robot model which attaches another model file can be loaded."""
    # Older versions do not have sub-models, or do not support absolute paths for them
    pytest.importorskip("mujoco", minversion="3.2.3")
    robot_path = tmp_path / "robot"
    robot_path.mkdir()
    (robot_path / "tail.xml").write_text(
        '<mujoco><worldbody><body name="tail"><geom size="0.1"/></body></worldbody></mujoco>'
    )
    # Sub-models are only searched next to the file that refers to them, not in `meshdir` or next to the scene
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "tail.xml").write_text("<mujoco/>")
    (tmp_path / "tail.xml").write_text("<mujoco/>")
    (robot_path / "robot.xml").write_text(
        """<mujoco>
          <compiler meshdir="assets"/>
          <asset>
            <model name="tail" file="tail.xml"/>
          </asset>
          <worldbody>
            <body name="torso">
              <freejoint/>
              <geom size="0.2"/>
              <attach model="tail" body="tail" prefix="tail_"/>
            </body>
          </worldbody>
        </mujoco>"""
    )
    scene_path = tmp_path / "scene.xml"
    scene_path.write_text('<mujoco><include file="robot/robot.xml"/></mujoco>')
    mujoco.MjModel.from_xml_path(str(scene_path))

    env = gym.make("AntMaze_UMaze-v5", xml_file=str(scene_path))
    try:
        assert "tail_tail" in env.unwrapped._model_names.body_names
    finally:
        env.close()
