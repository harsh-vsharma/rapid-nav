"""Synthetic checks of the robot GT flow: pure rotation, a translating mover, occlusion."""

import math

import numpy as np
import robot_gt as G

H, W = 48, 64


def rot_y(a):
    """Rotation about the optical frame's y axis (down), i.e. a yaw of the robot."""
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return T


def test_pure_rotation_matches_homography():
    K = G.intrinsics(W, H)
    rng = np.random.default_rng(0)
    depth = rng.uniform(1.0, 5.0, (H, W)).astype(np.float32)
    cam1 = rot_y(0.02)
    # Depth at t+1 does not matter for the flow; make it consistent so pixels stay valid.
    flow, valid, mover = G.pair_flow(depth, np.full((H, W), np.nan, np.float32), np.eye(4),
                                     cam1, K=K)
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = np.stack([u, v, np.ones_like(u)], -1) @ (Km @ cam1[:3, :3].T @ np.linalg.inv(Km)).T
    expect = np.stack([x[..., 0] / x[..., 2] - u, x[..., 1] / x[..., 2] - v], -1)
    assert np.abs(flow - expect).max() < 1e-4
    assert not valid.any() and not mover.any()  # depth_t+1 NaN: nothing visible


def test_mover_moves_rigidly_and_static_does_not():
    K = G.intrinsics(W, H)
    depth = np.full((H, W), 4.0, np.float32)
    shape = {'kind': 'box', 'size': (1.0, 1.0, 1.0)}
    m0 = np.eye(4)
    m0[:3, 3] = (0.0, 0.0, 4.0)          # in front of the camera, its front face at z = 3.5
    depth[H // 2 - 2:H // 2 + 2, W // 2 - 2:W // 2 + 2] = 3.5
    m1 = m0.copy()
    m1[0, 3] += 0.1                      # 10 cm to the right (camera x)
    flow, valid, mover = G.pair_flow(depth, depth, np.eye(4), np.eye(4), [m0], [m1], [shape],
                                     K=K)
    fx = K[0]
    assert mover[H // 2, W // 2]
    assert math.isclose(flow[H // 2, W // 2, 0], fx * 0.1 / 3.5, rel_tol=1e-5)
    assert np.abs(flow[0, 0]).max() == 0.0 and valid[0, 0]


def test_occluded_pixel_is_invalid():
    depth0 = np.full((H, W), 4.0, np.float32)
    depth1 = depth0.copy()
    depth1[10, 10] = 2.0
    _, valid, _ = G.pair_flow(depth0, depth1, np.eye(4), np.eye(4))
    assert not valid[10, 10] and valid[11, 11]


def test_warp_error_prefers_true_flow():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 255, (H, W + 4, 3))
    img0, img1 = img[:, 2:W + 2], img[:, 0:W]   # content moves 2 px to the right
    flow = np.zeros((H, W, 2), np.float32)
    flow[..., 0] = 2.0
    valid = np.zeros((H, W), bool)
    valid[:, :W - 3] = True
    gt, zero = G.warp_error(img0, img1, flow, valid)
    assert gt < 1e-9 < zero


def test_loader_splits_gaps_and_finds_onsets(tmp_path):
    """Scenes split at gaps; the 10 pairs after a turn onset are flagged; GT loads back."""
    import csv
    import json

    import robot
    from PIL import Image

    seq = tmp_path / 'turn'
    (seq / 'rgb').mkdir(parents=True)
    (seq / 'gt').mkdir()
    n = 40
    stamps = np.arange(n) / 30.0
    meta = {'frames': n, 'gaps': [30], 'K': [100.0, 0, 32, 0, 100.0, 24, 0, 0, 1],
            'script': {'robot': [[0.0, 0.0, 0.0], [0.5, 0.0, 1.0], [0.8, 0.0, 0.0]]}}
    (seq / 'meta.json').write_text(json.dumps(meta))
    with open(seq / 'frames.csv', 'w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['frame', 'stamp', 'gyro_z'])
        for k in range(n):
            w.writerow([k, stamps[k], 1.0 if 15 <= k < 24 else 0.0])
    for k in range(n):
        Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(seq / 'rgb' / '{:06d}.png'.format(k))
        if k < n - 1:
            for part, arr in (('flow', np.zeros((H, W, 2), np.float32)),
                              ('valid', np.ones((H, W), bool)), ('mover', np.zeros((H, W), bool))):
                np.save(seq / 'gt' / '{:06d}_{}.npy'.format(k, part), arr)
    assert robot.list_scenes(tmp_path) == ['turn', 'turn@1']
    info = robot.scene_info(tmp_path, 'turn')
    assert info['onset_pairs'] == list(range(15, 25))
    assert len(info['dt']) == 30 and info['gyro'][14] == 1.0   # pair 14 ends at frame 15
    frames, gts = robot.load_scene(tmp_path, None, 'turn@1')
    assert len(frames) == 9 and len(gts) == 8 and gts[0].valid.all()
