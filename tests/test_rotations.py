import mujoco
import numpy as np
import pytest

from gymnasium_robotics.utils import rotations
from gymnasium_robotics.utils.rotations import point_quat2quat, quat2point_quat


@pytest.mark.parametrize("degrees", [0, 30, 60, 90, 120, 150, 179, 180])
@pytest.mark.parametrize("axis", [[0, 0, 1], [1, 0, 0], [1, 2, 2]])
def test_point_quat_round_trip(degrees, axis):
    """The round trip must keep the rotation for angles beyond 90 degrees too."""
    axis = np.array(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    half = np.deg2rad(degrees) / 2
    quat = np.concatenate([[np.cos(half)], np.sin(half) * axis])

    restored = point_quat2quat(quat2point_quat(quat))[0]

    assert np.linalg.norm(restored) == pytest.approx(1.0)
    # q and -q describe the same rotation
    assert min(
        np.abs(restored - quat).max(), np.abs(restored + quat).max()
    ) == pytest.approx(0.0, abs=1e-6)


def test_point_quat_round_trip_batch():
    quats = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [np.cos(np.pi / 3), 0.0, 0.0, np.sin(np.pi / 3)],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    restored = point_quat2quat(quat2point_quat(quats))
    assert np.allclose(np.abs(np.sum(restored * quats, axis=1)), 1.0)


@pytest.mark.parametrize("batch_shape", [(), (5,), (2, 3), (4, 4), (0,), (2, 0)])
def test_quat_mul_preserves_batch_axes(batch_shape):
    """Quaternion components stay on the last axis for every batch shape."""
    rng = np.random.default_rng(0)
    q0 = rotations.euler2quat(rng.uniform(-np.pi, np.pi, batch_shape + (3,)))
    q1 = rotations.euler2quat(rng.uniform(-np.pi, np.pi, batch_shape + (3,)))
    expected = np.empty_like(q0)
    for index in np.ndindex(batch_shape):
        mujoco.mju_mulQuat(expected[index], q0[index], q1[index])

    result = rotations.quat_mul(q0, q1)

    assert result.shape == q0.shape
    np.testing.assert_allclose(result, expected, atol=1e-12)
