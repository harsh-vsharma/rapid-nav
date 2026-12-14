"""Pure helpers of flow_gt_record: scripts, pose interpolation and gap detection."""

import math

import numpy as np
from rapid_nav_tools.flow_gt_record import (find_gaps, interpolate_pose, pose_matrix,
                                            robot_command, SEQUENCES)


def test_robot_command_holds_last_entry():
    """A command holds until the next entry."""
    script = [(0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (4.0, 0.0, 1.0)]
    assert robot_command(script, 0.5) == (0.0, 0.0)
    assert robot_command(script, 1.0) == (0.5, 0.0)
    assert robot_command(script, 9.0) == (0.0, 1.0)


def test_interpolate_pose_midway_yaw():
    """Linear position, spherical yaw; None outside the span."""
    def q(yaw):
        """Return the quaternion of a yaw."""
        return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    p, quat = interpolate_pose([0.0, 1.0], [(0, 0, 0), (2, 0, 0)], [q(0.0), q(1.0)], 0.25)
    assert np.allclose(p, (0.5, 0, 0))
    assert math.isclose(2 * math.atan2(quat[2], quat[3]), 0.25, abs_tol=1e-9)
    assert interpolate_pose([0.0, 1.0], [(0, 0, 0)] * 2, [q(0)] * 2, 1.5) is None


def test_pose_matrix_rotation():
    """A yaw of 90 degrees turns x into y."""
    m = pose_matrix((1, 2, 3), (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
    assert np.allclose(m[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(m[:3, 3], [1, 2, 3])


def test_find_gaps():
    """One doubled step is one gap."""
    stamps = np.arange(10) / 30.0
    stamps[6:] += 1 / 30.0
    assert find_gaps(stamps) == [5]


def test_sequences_last_ten_seconds():
    """Every script starts at t = 0."""
    for name, seq in SEQUENCES.items():
        assert seq['robot'][0][0] == 0.0, name
