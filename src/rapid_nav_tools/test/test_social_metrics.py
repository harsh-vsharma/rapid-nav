"""Tests of the social navigation metrics in rapid_nav_tools.track_metrics (synthetic tracks)."""

import math

import numpy as np
import pytest
from rapid_nav_tools.track_metrics import path_irregularity, social_metrics

ROBOT = 0.25


def straight_run(n=101, speed=0.5, dt=0.1):
    """Return a run along y = 0 from x = 0 at a constant speed, heading 0."""
    times = np.arange(n) * dt
    xy = np.column_stack([times * speed, np.zeros(n)])
    return times, xy, np.zeros(n)


def person_at(x, y, name='walker_1'):
    """Return a person standing still at (x, y)."""
    return {'name': name, 'times': [0.0], 'xy': [[x, y]], 'radius': 0.2}


def test_path_length_and_time():
    """10 s at 0.5 m/s is 5 m."""
    times, xy, yaw = straight_run()
    m = social_metrics(times, xy, yaw, [], ROBOT)
    assert m['path_length_m'] == pytest.approx(5.0)
    assert m['time_s'] == pytest.approx(10.0)
    assert m['min_person_distance_m'] is None
    assert m['intimate_time_s'] == 0.0 and m['personal_time_s'] == 0.0


def test_min_person_distance_is_centre_to_centre():
    """A person 1.0 m beside the path at x = 2.5: closest centre distance 1.0 m."""
    times, xy, yaw = straight_run()
    m = social_metrics(times, xy, yaw, [person_at(2.5, 1.0)], ROBOT)
    assert m['min_person_distance_m'] == pytest.approx(1.0)


def test_personal_zone_time():
    """Centre distance < 1.2 m while |x - 2.5| < sqrt(1.2^2 - 1^2) = 0.663 m: 2.65 s at 0.5 m/s."""
    times, xy, yaw = straight_run()
    m = social_metrics(times, xy, yaw, [person_at(2.5, 1.0)], ROBOT)
    half = math.sqrt(1.2 ** 2 - 1.0 ** 2)
    assert m['personal_time_s'] == pytest.approx(2 * half / 0.5, abs=0.11)
    # body clearance at best 1.0 - 0.2 - 0.25 = 0.55 m: never intimate
    assert m['intimate_time_s'] == 0.0


def test_intimate_zone_time():
    """Person 0.8 m beside the path: clearance < 0.45 m while centre distance < 0.9 m."""
    times, xy, yaw = straight_run()
    m = social_metrics(times, xy, yaw, [person_at(2.5, 0.8)], ROBOT)
    half = math.sqrt(0.9 ** 2 - 0.8 ** 2)
    assert m['intimate_time_s'] == pytest.approx(2 * half / 0.5, abs=0.11)
    assert m['personal_time_s'] > m['intimate_time_s']


def test_moving_person_and_nearest_of_several():
    """The nearest of two people counts; a person's track is interpolated in time."""
    times, xy, yaw = straight_run()
    walker = {'name': 'a', 'times': [0.0, 10.0], 'xy': [[5.0, 3.0], [5.0, 0.5]], 'radius': 0.2}
    m = social_metrics(times, xy, yaw, [walker, person_at(0.0, 4.0, 'b')], ROBOT)
    # at t = 10 s the robot is at (5, 0) and the walker at (5, 0.5)
    assert m['min_person_distance_m'] == pytest.approx(0.5)


def test_path_irregularity():
    """A straight run has none; a quarter turn over 5 m is (pi / 2) / 5 rad/m; still is None."""
    times, xy, yaw = straight_run()
    assert path_irregularity(times, xy, yaw) == 0.0
    turning = np.linspace(0.0, math.pi / 2, len(times))
    assert path_irregularity(times, xy, turning) == pytest.approx(math.pi / 10)
    # wrapping: 3.1 -> -3.1 is a turn of 0.083 rad, not 6.2
    assert path_irregularity([0, 1], [[0, 0], [1, 0]], [3.1, -3.1]) == pytest.approx(
        2 * math.pi - 6.2)
    assert path_irregularity([0, 1], [[0, 0], [0, 0]], [0.0, 1.0]) is None
