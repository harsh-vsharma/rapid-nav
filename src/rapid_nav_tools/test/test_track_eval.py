"""Tests of rapid_nav_tools.track_eval on synthetic runs."""

import math

import numpy as np
import pytest
from rapid_nav_tools.track_eval import (
    aggregate,
    bootstrap_ci,
    coverage,
    evaluate,
    greedy_match,
    score_run,
)

TIMES = [round(0.1 * k, 1) for k in range(101)]  # 0 .. 10 s


def walker(y=0.0, x0=2.0, speed=0.5):
    """Return (times, xy) of a walker moving along +x."""
    return TIMES, [[x0 + speed * t, y] for t in TIMES]


def robot_still():
    """Return the robot path: still at the origin, facing +x."""
    times = np.asarray(TIMES)
    return times, np.zeros((len(TIMES), 2)), np.zeros(len(TIMES))


def estimates(tracks_at):
    """Return est_tracks for the inner times; tracks_at(t) gives the obstacle dicts."""
    # inner times only: the truth velocity is a clamped finite difference at the path's ends
    return [{'t': t, 'source': 'lidar_kf', 'obstacles': tracks_at(t)} for t in TIMES[2:-2]]


def obstacle(tid, x, y, vx=0.5, vy=0.0):
    """Return an estimate dict."""
    return {'id': tid, 'x': x, 'y': y, 'vx': vx, 'vy': vy, 'r': 0.3, 'conf': 1.0,
            'psig': 0.1, 'vsig': 0.1}


def test_perfect_tracks():
    truth = {'w': walker()}
    est = estimates(lambda t: [obstacle('a', 2.0 + 0.5 * t, 0.0)])
    m = score_run(est, truth, robot_still(), 'lidar_kf')
    assert m['detection_rate'] == pytest.approx(1.0)
    assert m['position_rmse_m'] == pytest.approx(0.0, abs=1e-9)
    assert m['velocity_rmse_mps'] == pytest.approx(0.0, abs=1e-6)
    assert m['velocity_angle_mean_deg'] == pytest.approx(0.0, abs=1e-3)
    assert m['false_tracks_per_s'] == 0.0
    assert m['id_switches_per_obstacle'] == 0.0


def test_offset_tracks():
    truth = {'w': walker()}
    est = estimates(lambda t: [obstacle('a', 2.0 + 0.5 * t, 0.3, vx=0.0, vy=0.5)])
    m = score_run(est, truth, robot_still(), 'lidar_kf')
    assert m['position_rmse_m'] == pytest.approx(0.3)
    assert m['velocity_rmse_mps'] == pytest.approx(math.hypot(0.5, 0.5), rel=1e-3)
    assert m['velocity_angle_mean_deg'] == pytest.approx(90.0, abs=0.1)
    # offset beyond MATCH_M: nothing matches, the estimate is false
    est = estimates(lambda t: [obstacle('a', 2.0 + 0.5 * t, 0.8)])
    m = score_run(est, truth, robot_still(), 'lidar_kf')
    assert m['detection_rate'] == 0.0
    assert m['position_rmse_m'] is None
    assert m['false_tracks_per_s'] == pytest.approx(1 / 10.0)
    assert m['false_per_time_mean'] == pytest.approx(1.0)


def test_false_track_and_range():
    truth = {'w': walker(), 'far': walker(y=7.0)}  # 'far' is beyond 6 m from the robot
    est = estimates(lambda t: [obstacle('a', 2.0 + 0.5 * t, 0.0), obstacle('ghost', -3.0, 3.0)])
    m = score_run(est, truth, robot_still(), 'lidar_kf')
    assert m['detection_rate'] == pytest.approx(1.0)  # 'far' is not observable
    assert m['false_tracks_per_s'] == pytest.approx(1 / 10.0)
    assert m['false_per_time_mean'] == pytest.approx(1.0)


def test_id_switch():
    truth = {'w': walker()}
    est = estimates(lambda t: [obstacle('a' if t < 5.0 else 'b', 2.0 + 0.5 * t, 0.0)])
    m = score_run(est, truth, robot_still(), 'lidar_kf')
    assert m['id_switches_per_obstacle'] == 1.0
    assert m['false_tracks_per_s'] == 0.0


def test_camera_coverage():
    # walker behind the robot: observable for lidar, not for the camera
    truth = {'w': walker(x0=-4.0, speed=0.0)}
    est = estimates(lambda t: [])
    robot = robot_still()
    assert score_run(est, truth, robot, 'lidar_kf')['detection_rate'] == 0.0
    assert score_run(est, truth, robot, 'flow')['detection_rate'] is None
    assert score_run(est, truth, robot, 'fused')['detection_rate'] == 0.0
    assert coverage('fused_no_gov') == 'union'
    assert coverage('flow') == 'camera'
    assert coverage('lidar_kf_gov') == 'lidar'


def test_greedy_match_is_one_to_one():
    match = greedy_match([(0.0, 0.0), (0.1, 0.0)], [(0.05, 0.0)])
    assert len(match) == 1
    match = greedy_match([(0.0, 0.0), (1.0, 0.0)], [(0.9, 0.0), (0.2, 0.0)])
    assert match == {0: 1, 1: 0}


def test_evaluate_and_aggregate():
    samples = [[{'t': t, 'truth': [0.0, 0.0, 0.0]} for t in TIMES]]
    run = {'_path': 'r1/results.json', 'scenario': 'crossing', 'controller': 'mppi',
           'label': 'lidar_kf', 'scenario_seed': 1, 'samples': samples,
           'tracks': {'w': {'times': TIMES, 'xy': walker()[1]}},
           'est_tracks': estimates(lambda t: [obstacle('a', 2.0 + 0.5 * t, 0.0)])}
    other = dict(run, _path='r2/results.json')
    other['est_tracks'] = estimates(lambda t: [])
    off = {'_path': 'r3/results.json', 'scenario': 'crossing', 'controller': 'mppi',
           'label': 'off', 'samples': samples, 'tracks': run['tracks']}
    rows, skipped = evaluate([run, other, off])
    assert skipped == ['r3/results.json']
    cells = aggregate(rows)
    assert len(cells) == 1 and cells[0]['n'] == 2
    assert cells[0]['detection_rate'] == pytest.approx(0.5)
    assert cells[0]['position_rmse_m_n'] == 1


def test_bootstrap_ci():
    mean, low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert mean == 2.5 and 1.0 <= low <= mean <= high <= 4.0
    assert bootstrap_ci([]) == (None, None, None)
