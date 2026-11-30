"""Tests of the two-step scan transform of fusion_node (odom at the stamp, then map <- odom)."""

import math

from geometry_msgs.msg import Transform
import numpy as np
from rapid_nav_perception.flow_tracker import matrix_of
from rapid_nav_perception.fusion_node import compose, queue_action


def planar(x, y, yaw):
    """Return a Transform message for a planar pose."""
    t = Transform()
    t.translation.x, t.translation.y = x, y
    t.rotation.z, t.rotation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
    return t


def test_compose_matches_the_direct_transform():
    """Composing map <- odom and odom <- lidar gives map <- lidar."""
    map_odom = matrix_of(planar(1.0, -2.0, 0.5))
    odom_lidar = matrix_of(planar(0.3, 0.4, -1.2))
    direct = matrix_of(planar(1.0 + math.cos(0.5) * 0.3 - math.sin(0.5) * 0.4,
                              -2.0 + math.sin(0.5) * 0.3 + math.cos(0.5) * 0.4, -0.7))
    assert np.allclose(compose(map_odom, odom_lidar), direct)


def test_compose_moves_a_scan_point():
    """A point 1 m ahead of the lidar ends where the chained poses put it."""
    pose = compose(matrix_of(planar(2.0, 0.0, math.pi / 2)), matrix_of(planar(1.0, 0.0, 0.0)))
    point = pose @ np.array([1.0, 0.0, 0.0, 1.0])
    assert np.allclose(point[:2], [2.0, 2.0])


def test_queue_action():
    """A scan is processed once odom is known, waits briefly, and goes stale after the limit."""
    assert queue_action(True, 1.0, 0.3) == 'process'
    assert queue_action(False, 0.05, 0.3) == 'wait'
    assert queue_action(False, 0.31, 0.3) == 'stale'
