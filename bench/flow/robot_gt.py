"""
Exact ground-truth optical flow for recorded robot-camera sequences (pure numpy).

A sequence folder (written by rapid_nav_tools.flow_gt_record) holds rgb/<k>.png, depth/<k>.npy
(float32 metres, z-depth along the optical axis), poses.npz (stamps, 4x4 world poses of the
camera optical frame and of every mover) and meta.json (size, hfov, clip, mover shapes).

For a pair (t, t+1) every frame-t pixel is back-projected with its depth to the world. Points
inside a mover's shape at t (padded by 3 cm) move rigidly with that mover from t to t+1; all
other points are static. The point is then projected into frame t+1. Pixel centres sit at
half-integer positions (pixel (u, v) covers [u, u+1) x [v, v+1), centre (u+0.5, v+0.5)), the
same convention as sintel.py, and the principal point is the image centre (W/2, H/2).

Valid pixels: depth finite and inside the clip range, the point in front of camera t+1,
projected inside the image, and not occluded: |projected depth - depth_t+1 at the nearest
pixel| < 2 % of the depth + 2 cm.

    python bench/flow/robot_gt.py --seq <root>/<sequence> [--check]   # writes <seq>/gt/
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

PAD_M = 0.03
OCC_REL, OCC_ABS = 0.02, 0.02
HFOV = 1.211
CLIP = (0.1, 10.0)


def intrinsics(width, height, hfov=HFOV):
    """Return (fx, fy, cx, cy): square pixels, the principal point at the image centre."""
    fx = (width / 2.0) / math.tan(hfov / 2.0)
    return fx, fx, width / 2.0, height / 2.0


def backproject(depth, K):
    """Return (H, W, 3) camera-frame points of a z-depth image (optical frame: z forward)."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    u = np.arange(w, dtype=np.float64) + 0.5
    v = np.arange(h, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)
    z = depth.astype(np.float64)
    return np.stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z], axis=-1)


def transform(T, pts):
    """Apply a 4x4 transform to (..., 3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def inside_shape(local, shape, pad=PAD_M):
    """Return a mask of (..., 3) points in the mover frame (origin at its centre) in the shape."""
    if shape['kind'] == 'cylinder':
        return ((np.hypot(local[..., 0], local[..., 1]) <= shape['radius'] + pad)
                & (np.abs(local[..., 2]) <= shape['height'] / 2.0 + pad))
    sx, sy, sz = shape['size']
    return ((np.abs(local[..., 0]) <= sx / 2.0 + pad) & (np.abs(local[..., 1]) <= sy / 2.0 + pad)
            & (np.abs(local[..., 2]) <= sz / 2.0 + pad))


def pair_flow(depth0, depth1, cam0, cam1, movers0=(), movers1=(), shapes=(), K=None,
              clip=CLIP):
    """
    Return (flow (H, W, 2) float32, valid (H, W) bool, mover (H, W) bool) for a pair.

    cam0, cam1: 4x4 world poses of the camera at t and t+1; movers0/1: 4x4 world poses of each
    mover at t and t+1; shapes: their shape dicts (kind cylinder: radius, height; box: size).
    """
    h, w = depth0.shape
    if K is None:
        K = intrinsics(w, h)
    fx, fy, cx, cy = K
    d0 = depth0.astype(np.float64)
    ok = np.isfinite(d0) & (d0 >= clip[0]) & (d0 < clip[1])
    d0 = np.where(ok, d0, 1.0)
    world = transform(cam0, backproject(d0, K))
    moved = world.copy()
    mover = np.zeros((h, w), bool)
    for m0, m1, shape in zip(movers0, movers1, shapes):
        if not (np.all(np.isfinite(m0)) and np.all(np.isfinite(m1))):
            continue
        local = transform(np.linalg.inv(m0), world)
        sel = inside_shape(local, shape) & ok & ~mover  # first mover wins on overlap
        moved[sel] = transform(m1, local[sel])
        mover |= sel
    cam_pts = transform(np.linalg.inv(cam1), moved)
    z1 = cam_pts[..., 2]
    front = z1 > 1e-6
    zs = np.where(front, z1, 1.0)
    x1 = fx * cam_pts[..., 0] / zs + cx
    y1 = fy * cam_pts[..., 1] / zs + cy
    u = np.arange(w, dtype=np.float64)[None, :] + 0.5
    v = np.arange(h, dtype=np.float64)[:, None] + 0.5
    flow = np.stack([x1 - u, y1 - v], axis=-1)
    inimg = front & (x1 >= 0) & (x1 < w) & (y1 >= 0) & (y1 < h)
    iu = np.clip(np.floor(x1).astype(np.int64), 0, w - 1)
    iv = np.clip(np.floor(y1).astype(np.int64), 0, h - 1)
    d1 = depth1.astype(np.float64)[iv, iu]
    visible = np.isfinite(d1) & (np.abs(z1 - d1) < OCC_REL * np.abs(z1) + OCC_ABS)
    valid = ok & inimg & visible
    return flow.astype(np.float32), valid, mover & valid


def warp_error(img0, img1, flow, valid):
    """Return (mean |I0 - I1(x + flow)|, mean |I0 - I1(x)|) over valid pixels (grey, 0-255)."""
    g0 = img0.astype(np.float64).mean(axis=-1)
    g1 = img1.astype(np.float64).mean(axis=-1)
    h, w = g0.shape
    xs = np.arange(w)[None, :] + flow[..., 0].astype(np.float64)
    ys = np.arange(h)[:, None] + flow[..., 1].astype(np.float64)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax, ay = xs - x0, ys - y0
    warped = ((g1[y0, x0] * (1 - ax) + g1[y0, x1] * ax) * (1 - ay)
              + (g1[y1, x0] * (1 - ax) + g1[y1, x1] * ax) * ay)
    if not valid.any():
        return float('nan'), float('nan')
    return (float(np.abs(g0 - warped)[valid].mean()), float(np.abs(g0 - g1)[valid].mean()))


def load_sequence(seq):
    """Return (meta, poses dict, mover names, shapes, K, clip) of a sequence folder."""
    seq = Path(seq)
    meta = json.loads((seq / 'meta.json').read_text())
    poses = dict(np.load(seq / 'poses.npz'))
    names = sorted(meta.get('movers', {}))
    shapes = [meta['movers'][n] for n in names]
    h, w = meta['size']
    K = intrinsics(w, h, meta.get('hfov', HFOV))
    if meta.get('K'):  # focal lengths from the recorded camera info; centre stays (W/2, H/2)
        K = (float(meta['K'][0]), float(meta['K'][4]), w / 2.0, h / 2.0)
    return meta, poses, names, shapes, K, tuple(meta.get('clip', CLIP))


def gap_pairs(meta):
    """Return the set of pair indices that span a recording gap (dropped)."""
    return set(int(i) for i in meta.get('gaps', []))


def write_gt(seq, check=False):
    """Compute and store gt/<k>_flow.npy, _valid.npy, _mover.npy; return per-pair check rows."""
    from sintel import read_png

    seq = Path(seq)
    meta, poses, names, shapes, K, clip = load_sequence(seq)
    out = seq / 'gt'
    out.mkdir(exist_ok=True)
    n = meta['frames']
    gaps = gap_pairs(meta)
    rows = []
    depth_next = np.load(seq / 'depth' / '{:06d}.npy'.format(0))
    for k in range(n - 1):
        depth0, depth_next = depth_next, np.load(seq / 'depth' / '{:06d}.npy'.format(k + 1))
        if k in gaps:
            continue
        flow, valid, mover = pair_flow(
            depth0, depth_next, poses['camera'][k], poses['camera'][k + 1],
            [poses[m][k] for m in names], [poses[m][k + 1] for m in names], shapes, K, clip)
        np.save(out / '{:06d}_flow.npy'.format(k), flow)
        np.save(out / '{:06d}_valid.npy'.format(k), valid)
        np.save(out / '{:06d}_mover.npy'.format(k), mover)
        row = {'pair': k, 'valid': float(valid.mean()), 'mover_px': int(mover.sum()),
               'mag_mean': float(np.hypot(flow[..., 0], flow[..., 1])[valid].mean())
               if valid.any() else float('nan')}
        if check:
            img0 = read_png(seq / 'rgb' / '{:06d}.png'.format(k))
            img1 = read_png(seq / 'rgb' / '{:06d}.png'.format(k + 1))
            row['photo_gt'], row['photo_zero'] = warp_error(img0, img1, flow, valid)
            if mover.any():
                row['photo_gt_mover'], row['photo_zero_mover'] = warp_error(img0, img1, flow,
                                                                            mover)
        rows.append(row)
    return rows


def main(argv=None):
    """Write the GT flow of one or more sequences and print the photometric check."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--seq', nargs='+', required=True)
    p.add_argument('--check', action='store_true', help='photometric warp check per pair')
    args = p.parse_args(argv)
    for seq in args.seq:
        rows = write_gt(seq, args.check)
        (Path(seq) / 'gt' / 'check.json').write_text(json.dumps(rows))
        summary = {'pairs': len(rows),
                   'valid': float(np.mean([r['valid'] for r in rows])),
                   'mag_mean': float(np.nanmean([r['mag_mean'] for r in rows]))}
        for key in ('photo_gt', 'photo_zero', 'photo_gt_mover', 'photo_zero_mover'):
            vals = [r[key] for r in rows if key in r]
            if vals:
                summary[key] = float(np.nanmean(vals))
        (Path(seq) / 'gt' / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(Path(seq).name, json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
