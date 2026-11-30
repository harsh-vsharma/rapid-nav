"""
Robot-camera flow set: the same interface as sintel.py for the bench runner.

Layout: <root>/<sequence>/rgb/<k>.png, depth/, poses.npz, meta.json, frames.csv (from
rapid_nav_tools.flow_gt_record) and gt/<k>_flow.npy, _valid.npy, _mover.npy (from robot_gt.py).
Every sequence is 640x480, the camera's native size. Pairs that span a recording gap are dropped
by splitting the sequence into scenes '<sequence>' and '<sequence>@<n>' at each gap, so a scene
is always a run of consecutive frames.

A ground-truth item is a RobotGT (flow, valid, mover); metrics honour the valid mask and add
the EPE on mover pixels and on static pixels. The gyro of a pair is the mean IMU z rate over the
pair's interval (stored with its second frame); the predicted rotational flow is f |w_z| dt.
"""

import csv
import json
from pathlib import Path

import numpy as np

import metrics
from sintel import read_png

NATIVE = (480, 640)
ONSET_PAIRS = 10


class RobotGT:
    """Ground truth of one pair: flow (H, W, 2), valid and mover masks (H, W)."""

    def __init__(self, flow, valid, mover):
        """Keep the arrays."""
        self.flow, self.valid, self.mover = flow, valid, mover


def list_sequences(root):
    """Return the sorted sequence folder names that hold GT flow."""
    return sorted(p.name for p in Path(root).iterdir() if (p / 'gt').is_dir())


def _frames(seq):
    with open(Path(seq) / 'frames.csv', newline='') as stream:
        return list(csv.DictReader(stream))


def segments(meta):
    """Return [(first frame, last frame)] runs without gaps."""
    cuts = sorted(int(g) for g in meta.get('gaps', []))
    out, start = [], 0
    for g in cuts:
        out.append((start, g))
        start = g + 1
    out.append((start, meta['frames'] - 1))
    return [(a, b) for a, b in out if b > a]


def list_scenes(root, pass_name=None):
    """Return the scene names (sequences split at gaps)."""
    del pass_name
    names = []
    for seq in list_sequences(root):
        meta = json.loads((Path(root) / seq / 'meta.json').read_text())
        for n, _ in enumerate(segments(meta)):
            names.append(seq if n == 0 else '{}@{}'.format(seq, n))
    return names


def _split(scene):
    seq, _, n = scene.partition('@')
    return seq, int(n or 0)


def scene_info(root, scene):
    """
    Return per-pair side information of a scene: stamps dt (s), gyro z (rad/s), focal (px),
    and the pair indices (in the scene) that follow a turn onset of the robot script.
    """
    seq, n = _split(scene)
    folder = Path(root) / seq
    meta = json.loads((folder / 'meta.json').read_text())
    a, b = segments(meta)[n]
    rows = _frames(folder)
    stamps = np.array([float(r['stamp']) for r in rows])
    gyro = np.array([float(r['gyro_z']) for r in rows])
    dt = np.diff(stamps)[a:b]
    pair_gyro = gyro[a + 1:b + 1]
    onsets = []
    prev_w = 0.0
    for start, _, w in meta['script']['robot']:
        if abs(w) > 1e-9 and abs(prev_w) <= 1e-9:
            onsets.append(start)
        prev_w = w
    t = stamps - stamps[0]
    after = set()
    for t_on in onsets:
        k = int(np.searchsorted(t, t_on))
        for i in range(k, k + ONSET_PAIRS):
            if a <= i < b:
                after.add(i - a)
    return {'dt': dt, 'gyro': pair_gyro, 'focal': float(meta['K'][0]) if meta.get('K') else None,
            'onset_pairs': sorted(after), 'first_frame': a}


def load_scene(root, pass_name, scene, size=None):
    """Return (frames, gts) of a scene; size must be None or the native 480x640."""
    del pass_name
    if size not in (None, NATIVE):
        raise ValueError('the robot set is evaluated at its native 640x480 only')
    seq, n = _split(scene)
    folder = Path(root) / seq
    meta = json.loads((folder / 'meta.json').read_text())
    a, b = segments(meta)[n]
    frames = [read_png(folder / 'rgb' / '{:06d}.png'.format(k)) for k in range(a, b + 1)]
    gts = []
    for k in range(a, b):
        base = folder / 'gt' / '{:06d}'.format(k)
        gts.append(RobotGT(np.load(str(base) + '_flow.npy'), np.load(str(base) + '_valid.npy'),
                           np.load(str(base) + '_mover.npy')))
    return frames, gts


def pair_metrics(pred, gt):
    """Return metrics.pair_metrics on valid pixels plus mover/static EPE sums and counts."""
    out = metrics.pair_metrics(pred, gt.flow, valid=gt.valid)
    err = metrics.epe_map(pred, gt.flow)
    static = gt.valid & ~gt.mover
    out.update({'mover_sum': float(err[gt.mover].sum()), 'mover_n': int(gt.mover.sum()),
                'static_sum': float(err[static].sum()), 'static_n': int(static.sum())})
    return out
