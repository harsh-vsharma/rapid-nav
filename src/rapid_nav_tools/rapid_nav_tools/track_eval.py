"""
Score the estimated tracks of navigation runs against the obstacles' true paths (no ROS).

Reads every results.json below a folder (nav_run bundles with 'est_tracks'), scores each run and
writes track_runs.csv (one row per run), track_cells.csv and track_report.md (per scenario,
controller and source: mean and 95 % bootstrap interval over the runs).

    python -m rapid_nav_tools.track_eval <folder> [--camera X Y YAW]

At each logged time the estimates are matched one-to-one to the true obstacle positions, greedy
by distance, within MATCH_M. An obstacle is observable when it is within LIDAR_RANGE_M of the
robot (lidar sources), in the camera's view (flow) or either (fused).
"""

import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from rapid_nav_tools.track_metrics import (
    angle_between_deg,
    in_view,
    interpolate_xy,
    MATCH_M,
    velocity_xy,
)

LIDAR_RANGE_M = 6.0
CAMERA_MOUNT = (0.175, 0.0, 0.0)  # x, y, axis yaw of the camera in the robot frame (URDF)
MOVING_MPS = 0.2  # truth speed above which the velocity angle is scored
BOOTSTRAP_N = 2000
METRICS = (
    ('detection_rate', 'detection rate', 3),
    ('false_tracks_per_s', 'false tracks/s', 3),
    ('false_per_time_mean', 'false estimates per time', 3),
    ('position_rmse_m', 'position RMSE m', 3),
    ('velocity_rmse_mps', 'velocity RMSE m/s', 3),
    ('velocity_angle_mean_deg', 'velocity angle error deg', 1),
    ('id_switches_per_obstacle', 'ID switches/obstacle', 2),
)


def coverage(source):
    """Return the coverage rule of a source: 'camera', 'union' or 'lidar'."""
    if source.startswith('flow'):
        return 'camera'
    if source.startswith('fused'):
        return 'union'
    return 'lidar'


def observable(rule, robot_xy, robot_yaw, camera, point):
    """Return True when the obstacle at point can be seen under the coverage rule."""
    near = math.hypot(point[0] - robot_xy[0], point[1] - robot_xy[1]) <= LIDAR_RANGE_M
    if rule == 'lidar':
        return near
    seen = in_view(robot_xy, robot_yaw, camera, point)
    return seen if rule == 'camera' else (seen or near)


def greedy_match(estimates_xy, truth_xy, radius=MATCH_M):
    """
    Return {estimate index: truth index}: one-to-one, closest pairs first, within radius.

    estimates_xy, truth_xy: lists of (x, y).
    """
    pairs = []
    for i, e in enumerate(estimates_xy):
        for j, p in enumerate(truth_xy):
            d = math.hypot(e[0] - p[0], e[1] - p[1])
            if d <= radius:
                pairs.append((d, i, j))
    pairs.sort()
    used_e, used_t, match = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_e and j not in used_t:
            match[i] = j
            used_e.add(i)
            used_t.add(j)
    return match


def robot_path(samples):
    """Return (times, xy, yaw) arrays of the robot's true pose from nav_run's samples per goal."""
    rows = [s for goal in samples for s in goal if s.get('truth') is not None]
    rows.sort(key=lambda s: s['t'])
    times = np.asarray([s['t'] for s in rows], dtype=np.float64)
    xy = np.asarray([s['truth'][:2] for s in rows], dtype=np.float64).reshape(-1, 2)
    yaw = np.unwrap(np.asarray([s['truth'][2] for s in rows], dtype=np.float64))
    return times, xy, yaw


def score_run(est_tracks, truth, robot, source, camera=CAMERA_MOUNT):
    """
    Score one run's estimated tracks.

    est_tracks: results.json 'est_tracks'. truth: {name: (times, xy)}. robot: (times, xy, yaw).
    Only logged times within the robot's recorded span count. Returns a dict of metrics, None
    where nothing was measured. false_tracks_per_s counts track ids that were unmatched in more
    than half of their logged times, per second of the run (the definition of track_metrics).
    """
    r_times, r_xy, r_yaw = robot
    rule = coverage(source)
    names = sorted(truth)
    observable_n = detected_n = times_n = false_n = 0
    pos_sq, vel_sq, angles = [], [], []
    track_counts = {}  # id -> [times present, times unmatched]
    last_id = {}  # truth name -> estimate id matched last time
    switches = 0
    for entry in est_tracks:
        t = entry['t']
        if len(r_times) == 0 or t < r_times[0] or t > r_times[-1]:
            continue
        times_n += 1
        rxy = (float(np.interp(t, r_times, r_xy[:, 0])), float(np.interp(t, r_times, r_xy[:, 1])))
        ryaw = float(np.interp(t, r_times, r_yaw))
        truth_xy = [interpolate_xy(*truth[n], t) for n in names]
        estimates = entry['obstacles']
        match = greedy_match([(e['x'], e['y']) for e in estimates], truth_xy)
        matched_truth = {j: i for i, j in match.items()}
        for j, name in enumerate(names):
            if observable(rule, rxy, ryaw, camera, truth_xy[j]):
                observable_n += 1
                detected_n += 1 if j in matched_truth else 0
        for i, e in enumerate(estimates):
            counts = track_counts.setdefault(e['id'], [0, 0])
            counts[0] += 1
            if i not in match:
                counts[1] += 1
                false_n += 1
                continue
            name = names[match[i]]
            p = truth_xy[match[i]]
            pos_sq.append((e['x'] - p[0]) ** 2 + (e['y'] - p[1]) ** 2)
            v = velocity_xy(*truth[name], t)
            if v is not None:
                vel_sq.append((e['vx'] - v[0]) ** 2 + (e['vy'] - v[1]) ** 2)
                if math.hypot(*v) > MOVING_MPS:
                    angle = angle_between_deg((e['vx'], e['vy']), v)
                    if not math.isnan(angle):
                        angles.append(angle)
            if name in last_id and last_id[name] != e['id']:
                switches += 1
            last_id[name] = e['id']
    duration = float(r_times[-1] - r_times[0]) if len(r_times) > 1 else 0.0
    false_ids = [k for k, (n, f) in track_counts.items() if f * 2 > n]
    return {
        'times': times_n,
        'duration_s': duration,
        'observable': observable_n,
        'detection_rate': (detected_n / observable_n) if observable_n else None,
        'false_tracks_per_s': (len(false_ids) / duration) if duration > 0 and times_n else None,
        'false_per_time_mean': (false_n / times_n) if times_n else None,
        'position_rmse_m': math.sqrt(sum(pos_sq) / len(pos_sq)) if pos_sq else None,
        'velocity_rmse_mps': math.sqrt(sum(vel_sq) / len(vel_sq)) if vel_sq else None,
        'velocity_angle_mean_deg': (sum(angles) / len(angles)) if angles else None,
        'id_switches_per_obstacle': (switches / len(last_id)) if last_id else None,
    }


def bootstrap_ci(values, n=BOOTSTRAP_N, seed=0):
    """Return (mean, low, high): the mean and its 95 % percentile bootstrap interval."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None, None, None
    mean = float(values.mean())
    if values.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n, values.size))].mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_runs(folder):
    """Return the parsed results.json of every bundle below folder (sorted by path)."""
    runs = []
    for root, _, files in sorted(os.walk(folder)):
        if 'results.json' in files:
            path = os.path.join(root, 'results.json')
            with open(path, encoding='utf-8') as handle:
                data = json.load(handle)
            data['_path'] = os.path.relpath(path, folder)
            runs.append(data)
    return runs


def evaluate(runs, camera=CAMERA_MOUNT):
    """Return (rows, skipped): one metrics row per run with est_tracks, and the paths skipped."""
    rows, skipped = [], []
    for run in runs:
        if 'est_tracks' not in run or not run.get('tracks'):
            skipped.append(run['_path'])
            continue
        source = run.get('label') or run.get('hazards')
        truth = {n: (t['times'], t['xy']) for n, t in run['tracks'].items() if t['times']}
        row = {'path': run['_path'], 'scenario': run['scenario'],
               'controller': run['controller'], 'source': source,
               'scenario_seed': run.get('scenario_seed')}
        row.update(score_run(run['est_tracks'], truth, robot_path(run['samples']), source, camera))
        rows.append(row)
    return rows, skipped


def aggregate(rows):
    """Return one row per (scenario, controller, source) with n and mean/low/high per metric."""
    cells = {}
    for row in rows:
        cells.setdefault((row['scenario'], row['controller'], row['source']), []).append(row)
    out = []
    for key in sorted(cells):
        cell = {'scenario': key[0], 'controller': key[1], 'source': key[2],
                'n': len(cells[key])}
        for metric, _, _ in METRICS:
            values = [r[metric] for r in cells[key] if r[metric] is not None]
            mean, low, high = bootstrap_ci(values)
            cell[metric] = mean
            cell[metric + '_lo'] = low
            cell[metric + '_hi'] = high
            cell[metric + '_n'] = len(values)
        out.append(cell)
    return out


def write_csv(path, rows):
    """Write dict rows to a CSV file (columns of the first row)."""
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt_ci(cell, metric, digits):
    """Return 'mean [low, high]' of a metric in a cell, or '-'."""
    if cell[metric] is None:
        return '-'
    form = '{:.%df}' % digits
    text = form.format(cell[metric])
    if cell[metric + '_n'] > 1:
        text += ' [{}, {}]'.format(form.format(cell[metric + '_lo']),
                                   form.format(cell[metric + '_hi']))
    return text


def report_text(cells, skipped, camera):
    """Return the Markdown report of the cells."""
    lines = ['# Tracking quality per scenario, controller and source', '',
             'Mean over runs [95 % bootstrap interval]. Matching: one-to-one, greedy by distance, '
             'within {} m. Observable: within {} m of the robot (lidar sources), in the camera '
             'view (flow; camera mount x {:.3f} y {:.3f} yaw {:.3f}) or either (fused). False '
             'tracks/s: track ids unmatched in more than half of their logged times, per second '
             'of the run. Velocity angle: truth speed > {} m/s.'.format(
                 MATCH_M, LIDAR_RANGE_M, camera[0], camera[1], camera[2], MOVING_MPS), '']
    header = ['scenario', 'controller', 'source', 'n'] + [label for _, label, _ in METRICS]
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for cell in cells:
        values = [cell['scenario'], cell['controller'], cell['source'], str(cell['n'])]
        values += [fmt_ci(cell, metric, digits) for metric, _, digits in METRICS]
        lines.append('| ' + ' | '.join(values) + ' |')
    if skipped:
        lines += ['', 'Skipped (no est_tracks or no truth tracks): {} bundle(s).'.format(
            len(skipped))]
    return '\n'.join(lines) + '\n'


def parse_arguments(argv):
    """Return the command-line arguments."""
    parser = argparse.ArgumentParser(description='Score logged tracks against the truth.')
    parser.add_argument('folder', help='folder with nav_run bundles (searched recursively)')
    parser.add_argument('--camera', type=float, nargs=3, default=CAMERA_MOUNT,
                        metavar=('X', 'Y', 'YAW'), help='camera in the robot frame')
    parser.add_argument('--out', default=None, help='output folder (default: the input folder)')
    return parser.parse_args(argv)


def main(argv=None):
    """Score every bundle below the folder and write the CSV files and the report."""
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    out = args.out or args.folder
    camera = tuple(args.camera)
    rows, skipped = evaluate(load_runs(args.folder), camera)
    cells = aggregate(rows)
    write_csv(os.path.join(out, 'track_runs.csv'), rows)
    write_csv(os.path.join(out, 'track_cells.csv'), cells)
    with open(os.path.join(out, 'track_report.md'), 'w', encoding='utf-8') as handle:
        handle.write(report_text(cells, skipped, camera))
    print('{} runs scored, {} skipped, {} cells -> {}'.format(
        len(rows), len(skipped), len(cells), os.path.join(out, 'track_report.md')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
