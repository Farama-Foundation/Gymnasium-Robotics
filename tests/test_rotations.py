"""Regression tests for rotation utilities."""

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


def test_quat_rot_vec_matches_matrix_action():
    q = rotations.euler2quat(np.arange(18).reshape(2, 3, 3) / 10)
    v = np.arange(18).reshape(2, 3, 3)
    expected = (rotations.quat2mat(q) @ v[..., None])[..., 0]
    np.testing.assert_allclose(rotations.quat_rot_vec(q, v), expected, atol=1e-12)


def test_quat2mat_mixed_zero_and_nonzero_norms():
    with np.errstate(divide="raise", invalid="raise"):
        matrices = rotations.quat2mat([[0, 0, 0, 0], [0, 0, 0, 2]])
    np.testing.assert_array_equal(matrices, [np.eye(3), np.diag([-1, -1, 1])])


def test_quat2axisangle_half_turn_roundoff():
    q = np.array([0, np.nextafter(1.0, 2.0), 0, 0])
    with np.errstate(invalid="raise"):
        axis, angle = rotations.quat2axisangle(q)
    np.testing.assert_allclose(axis, [1, 0, 0])
    np.testing.assert_allclose(angle, np.pi)


def test_quat2point_quat_identity_in_batch():
    with np.errstate(divide="raise", invalid="raise"):
        points = rotations.quat2point_quat(np.array([[1.0, 0, 0, 0], [0.0, 0, 1, 0]]))
    np.testing.assert_allclose(points, [[0, 1, 0, 0, 0], [0, -1, 0, 1, 0]], atol=1e-12)


def test_mat2quat_empty_rollout():
    assert rotations.mat2quat(np.empty((2, 0, 3, 3))).shape == (2, 0, 4)


def test_unit_vector_list_into_buffer():
    out = np.empty(3)
    assert rotations.unit_vector([3.0, 4.0, 0.0], out=out) is None
    np.testing.assert_allclose(out, [0.6, 0.8, 0.0])


def test_slerp_small_rotation_midpoint():
    angle = 1e-4
    start = np.array([1.0, 0.0, 0.0, 0.0])
    end = np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)])
    midpoint = rotations.quat_slerp(start, end, 0.5)
    np.testing.assert_allclose(
        midpoint, [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)], atol=1e-8
    )
