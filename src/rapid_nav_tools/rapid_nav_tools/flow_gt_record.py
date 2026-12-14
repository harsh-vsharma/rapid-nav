"""
Record robot-camera sequences for ground-truth optical flow.

Drives the robot with a scripted cmd_vel (no Nav2) and scripted movers, and stores per camera
frame: the RGB image (PNG), the depth image (float32 metres, .npy), the sim stamp, the camera
pose in the world frame from the truth robot pose (/ground_truth/odom, base_footprint) composed
with the URDF transform base_footprint -> camera_optical_frame (from tf), the IMU gyro z, and
every mover's truth pose. The world frame is Gazebo's world, which is the map frame of the arena.

Run next to a sim started without navigation (slow, e.g. rtf:=0.3, so no frame is dropped):

    ros2 launch rapid_nav_bringup sim.launch.py headless:=true navigation:=false rtf:=0.3 \
        x:=-3.5 y:=0.0 yaw:=0.0 &
    python3 -m rapid_nav_tools.flow_gt_record --sequence straight --out /data/flow_robot

Writes <out>/<sequence>/rgb/000000.png, depth/000000.npy, frames.csv (one row per frame) and
meta.json (intrinsics, camera extrinsic, mover shapes, the script, gaps found). Pose
interpolation: linear in position and spherical in orientation between the two truth samples
around the frame stamp.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

FPS = 30.0
SETTLE_S = 2.0              # sim seconds after the first frame before recording starts
CONTROL_HZ = 50.0
GAP_FACTOR = 1.5            # a stamp step above 1.5 frame periods is a gap

# Robot script: (start time s, vx m/s, wz rad/s), held until the next entry; start pose.
# Movers: name, shape, path, speed, start time (s after recording starts).
SEQUENCES = {
    'straight': {
        'start': (-3.5, 0.0, 0.0),
        'robot': [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0)],
        'movers': [],
    },
    'turn': {
        'start': (-1.0, 0.0, 0.0),
        'robot': [(0.0, 0.0, 0.0), (1.0, 0.0, 0.5), (4.0, 0.0, 0.0), (5.0, 0.0, 1.0),
                  (8.0, 0.0, 0.0)],
        'movers': [],
    },
    'arc': {
        'start': (-3.0, 0.5, 0.0),  # clear of crate_2 (the first take drove into it)
        'robot': [(0.0, 0.0, 0.0), (1.0, 0.4, 0.4), (5.5, 0.0, 0.0), (6.5, 0.4, -0.4)],
        'movers': [],
    },
    'crossing': {
        'start': (-2.5, 0.0, 0.0),
        'robot': [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0)],
        'movers': [{'name': 'walker_1', 'shape': 'person', 'speed': 0.5, 'start_s': 2.0,
                    'path': [{'x': 1.5, 'y': -2.0}, {'x': 1.5, 'y': 2.0}]}],
    },
    'turn_walker': {
        'start': (-1.0, 0.0, 0.0),
        'robot': [(0.0, 0.0, 0.0), (3.0, 0.0, 1.0), (4.5, 0.0, 0.0), (6.0, 0.0, -1.0),
                  (7.5, 0.0, 0.0)],
        'movers': [{'name': 'walker_1', 'shape': 'person', 'speed': 0.4, 'start_s': 0.0,
                    'path': [{'x': 1.5, 'y': -2.0}, {'x': 1.5, 'y': 2.0}]}],
    },
    'head_on': {
        'start': (-3.5, 0.0, 0.0),
        'robot': [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (7.5, 0.0, 0.0)],
        'movers': [{'name': 'walker_1', 'shape': 'person', 'speed': 0.4, 'start_s': 0.5,
                    'stop_s': 7.5, 'path': [{'x': 4.2, 'y': 0.0}, {'x': -4.2, 'y': 0.0}]}],
    },
}
# The warehouse pass repeats the crossing script in another world.
SEQUENCES['crossing_warehouse'] = dict(SEQUENCES['crossing'])


def robot_command(script, t):
    """Return (vx, wz) of a robot script at t seconds after recording starts."""
    vx, wz = 0.0, 0.0
    for start, v, w in script:
        if t >= start:
            vx, wz = v, w
    return vx, wz


def quat_to_matrix(q):
    """Return the 3x3 rotation of a quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(p, q):
    """Return the 4x4 transform of a position (x, y, z) and a quaternion (x, y, z, w)."""
    out = np.eye(4)
    out[:3, :3] = quat_to_matrix(q)
    out[:3, 3] = p
    return out


def slerp(q0, q1, a):
    """Return the spherical interpolation of two quaternions (x, y, z, w) at a in [0, 1]."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    s = math.sin(theta)
    return (math.sin((1 - a) * theta) * q0 + math.sin(a * theta) * q1) / s


def interpolate_pose(times, positions, quats, t):
    """
    Return (position, quaternion) at time t from sorted samples, or None outside their span.

    times (N,), positions (N, 3), quats (N, 4) as (x, y, z, w).
    """
    times = np.asarray(times, float)
    if len(times) == 0 or t < times[0] or t > times[-1]:
        return None
    k = int(np.searchsorted(times, t, side='right'))
    if k >= len(times):
        return np.asarray(positions[-1], float), np.asarray(quats[-1], float)
    i = k - 1
    span = times[k] - times[i]
    a = 0.0 if span <= 0 else (t - times[i]) / span
    p = (1 - a) * np.asarray(positions[i], float) + a * np.asarray(positions[k], float)
    return p, slerp(quats[i], quats[k], a)


def find_gaps(stamps, fps=FPS):
    """Return the indices i where the step stamps[i] -> stamps[i + 1] is a gap."""
    steps = np.diff(np.asarray(stamps, float))
    return [int(i) for i in np.nonzero(steps > GAP_FACTOR / fps)[0]]


def parse_args(argv=None):
    """Return the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--sequence', required=True, choices=sorted(SEQUENCES))
    p.add_argument('--out', required=True)
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--world', default='arena', help='Gazebo world name (for spawning movers)')
    p.add_argument('--timeout', type=float, default=900.0, help='wall seconds before giving up')
    return p.parse_args(argv)


def main(argv=None):
    """Record one sequence."""
    args = parse_args(argv)
    import rclpy
    import rclpy.parameter
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, Imu
    from tf2_ros import Buffer, TransformListener
    from PIL import Image as PILImage
    from rapid_nav_tools.scenarios import (body_command, obstacle_sdf, obstacle_topics,
                                           PathFollower, SHAPES, spawn_height)

    seq = SEQUENCES[args.sequence]
    out = Path(args.out) / args.sequence
    (out / 'rgb').mkdir(parents=True, exist_ok=True)
    (out / 'depth').mkdir(parents=True, exist_ok=True)

    bridge = None
    for m in seq['movers']:
        cmd = ['ros2', 'run', 'ros_gz_sim', 'create', '-world', args.world, '-name', m['name'],
               '-x', str(m['path'][0]['x']), '-y', str(m['path'][0]['y']),
               '-z', str(spawn_height(m['shape'])), '-string', obstacle_sdf(m['name'], m['shape'])]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if res.returncode != 0:
            raise RuntimeError('spawn of {} failed: {}'.format(m['name'], res.stderr[-400:]))
    if seq['movers']:
        topics = []
        for m in seq['movers']:
            c, o = obstacle_topics(m['name'])
            topics += [c + '@geometry_msgs/msg/Twist]gz.msgs.Twist',
                       o + '@nav_msgs/msg/Odometry[gz.msgs.Odometry']
        bridge = subprocess.Popen(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge'] + topics
                                  + ['--ros-args', '-p', 'use_sim_time:=true'])

    rclpy.init()
    node = Node('flow_gt_record', parameter_overrides=[
        rclpy.parameter.Parameter('use_sim_time', rclpy.parameter.Parameter.Type.BOOL, True)])
    reliable = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)

    def stamp_of(msg):
        return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    truth = {'robot': ([], [], [])}
    for m in seq['movers']:
        truth[m['name']] = ([], [], [])
    gyro = ([], [])
    state = {'info': None, 'rgb': {}, 'depth': {}, 'stamps': [], 't0': None, 'first': None,
             'done': False}

    def on_odom(key):
        def cb(msg):
            t, p, q = truth[key]
            t.append(stamp_of(msg))
            pp, oo = msg.pose.pose.position, msg.pose.pose.orientation
            p.append((pp.x, pp.y, pp.z))
            q.append((oo.x, oo.y, oo.z, oo.w))
        return cb

    node.create_subscription(Odometry, '/ground_truth/odom', on_odom('robot'), reliable)
    for m in seq['movers']:
        node.create_subscription(Odometry, obstacle_topics(m['name'])[1], on_odom(m['name']),
                                 reliable)

    def on_imu(msg):
        gyro[0].append(stamp_of(msg))
        gyro[1].append(msg.angular_velocity.z)

    node.create_subscription(Imu, '/imu', on_imu, reliable)

    def on_info(msg):
        state['info'] = msg

    node.create_subscription(CameraInfo, '/camera/camera_info', on_info, 10)

    def store(kind, msg):
        t = stamp_of(msg)
        if state['first'] is None:
            state['first'] = t
        if state['t0'] is None and t >= state['first'] + SETTLE_S:
            state['t0'] = t
        if state['t0'] is None or state['done']:
            return
        state[kind][t] = msg
        while True:
            common = sorted(set(state['rgb']) & set(state['depth']))
            if not common:
                break
            ts = common[0]
            k = len(state['stamps'])
            rgb_msg, depth_msg = state['rgb'].pop(ts), state['depth'].pop(ts)
            h, w = rgb_msg.height, rgb_msg.width
            rgb = np.frombuffer(rgb_msg.data, np.uint8).reshape(h, rgb_msg.step)[:, :w * 3]
            PILImage.fromarray(rgb.reshape(h, w, 3)).save(out / 'rgb' / '{:06d}.png'.format(k))
            depth = np.frombuffer(depth_msg.data, np.float32).reshape(h, w)
            np.save(out / 'depth' / '{:06d}.npy'.format(k), depth)
            state['stamps'].append(ts)
            if len(state['stamps']) >= args.frames:
                state['done'] = True
                break

    node.create_subscription(Image, '/camera/image', lambda m: store('rgb', m), reliable)
    node.create_subscription(Image, '/camera/depth_image', lambda m: store('depth', m), reliable)

    cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)
    mover_pubs = {m['name']: node.create_publisher(Twist, obstacle_topics(m['name'])[0], 10)
                  for m in seq['movers']}
    followers = {m['name']: PathFollower(m['path'], m['speed'], 'once') for m in seq['movers']}

    def control():
        now = node.get_clock().now().nanoseconds * 1e-9
        t = None if state['t0'] is None else now - state['t0']
        vx, wz = robot_command(seq['robot'], t) if t is not None else (0.0, 0.0)
        if state['done']:
            vx, wz = 0.0, 0.0
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = vx, wz
        cmd_pub.publish(cmd)
        for m in seq['movers']:
            name = m['name']
            twist = Twist()
            ts, ps, qs = truth[name]
            moving = (t is not None and t >= m['start_s'] and t < m.get('stop_s', 1e9)
                      and not state['done'])
            if moving and ts:
                x, y, _ = ps[-1]
                qx, qy, qz, qw = qs[-1]
                roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
                pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
                yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                bvx, bvy, _ = followers[name].step(x, y, yaw)
                cr, sr = math.cos(yaw), math.sin(yaw)
                wvx, wvy = cr * bvx - sr * bvy, sr * bvx + cr * bvy
                c = body_command(wvx, wvy, roll, pitch, yaw)
                twist.linear.x, twist.linear.y, twist.linear.z = c[0], c[1], c[2]
                twist.angular.x, twist.angular.y, twist.angular.z = c[3], c[4], c[5]
            mover_pubs[name].publish(twist)

    node.create_timer(1.0 / CONTROL_HZ, control)

    started = time.time()
    extrinsic = None
    while rclpy.ok() and not state['done']:
        rclpy.spin_once(node, timeout_sec=0.05)
        if extrinsic is None:
            try:
                tr = tf_buffer.lookup_transform('base_footprint', 'camera_optical_frame', Time())
                tt, rr = tr.transform.translation, tr.transform.rotation
                extrinsic = pose_matrix((tt.x, tt.y, tt.z), (rr.x, rr.y, rr.z, rr.w))
            except Exception:  # noqa: BLE001 (tf not there yet)
                pass
        if time.time() - started > args.timeout:
            raise RuntimeError('timeout: {} frames recorded'.format(len(state['stamps'])))
    # Let the truth streams pass the last frame stamp, then stop everything.
    last = state['stamps'][-1]
    wait = time.time()
    while time.time() - wait < 30 and (not truth['robot'][0] or truth['robot'][0][-1] < last
                                       or any(truth[m['name']][0][-1] < last
                                              for m in seq['movers'] if truth[m['name']][0])):
        rclpy.spin_once(node, timeout_sec=0.05)
    cmd_pub.publish(Twist())
    for pub in mover_pubs.values():
        pub.publish(Twist())
    if extrinsic is None:
        raise RuntimeError('no tf base_footprint -> camera_optical_frame')

    info = state['info']
    stamps = state['stamps']
    rows = []
    gt, gz_ = np.asarray(gyro[0]), np.asarray(gyro[1])
    poses = {'camera': [], 'robot': []}
    poses.update({m['name']: [] for m in seq['movers']})
    for k, ts in enumerate(stamps):
        rp = interpolate_pose(*truth['robot'], ts)
        row = {'frame': k, 'stamp': '{:.6f}'.format(ts)}
        if rp is None:
            row['robot_ok'] = 0
            robot = np.full((4, 4), np.nan)
        else:
            row['robot_ok'] = 1
            robot = pose_matrix(*rp)
        cam = robot @ extrinsic
        poses['robot'].append(robot)
        poses['camera'].append(cam)
        lo = stamps[k - 1] if k else ts - 1.0 / FPS
        sel = (gt > lo) & (gt <= ts)
        row['gyro_z'] = '{:.6f}'.format(float(gz_[sel].mean())) if sel.any() else 'nan'
        row['gyro_n'] = int(sel.sum())
        for m in seq['movers']:
            mp = interpolate_pose(*truth[m['name']], ts)
            poses[m['name']].append(np.full((4, 4), np.nan) if mp is None else pose_matrix(*mp))
            row[m['name'] + '_ok'] = int(mp is not None)
        rows.append(row)
    with open(out / 'frames.csv', 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out / 'poses.npz', stamps=np.asarray(stamps),
             **{k: np.asarray(v) for k, v in poses.items()})
    shapes = {m['name']: dict(SHAPES[m['shape']], shape=m['shape']) for m in seq['movers']}
    meta = {
        'sequence': args.sequence, 'world': args.world, 'frames': len(stamps),
        'size': [int(info.height), int(info.width)] if info else None,
        'K': list(info.k) if info else None,
        'camera_frame': 'camera_optical_frame (z forward, x right, y down)',
        'extrinsic_base_footprint_to_camera': extrinsic.tolist(),
        'movers': shapes, 'script': seq, 'gaps': find_gaps(stamps),
        'truth_rates_hz': {k: (len(v[0]) - 1) / max(v[0][-1] - v[0][0], 1e-9)
                           for k, v in truth.items() if len(v[0]) > 1},
        'imu_samples': int(len(gt)), 'wall_s': time.time() - started,
    }
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    node.get_logger().info('{}: {} frames, gaps at {}'.format(
        args.sequence, len(stamps), meta['gaps']))
    node.destroy_node()
    rclpy.shutdown()
    if bridge is not None:
        bridge.terminate()


if __name__ == '__main__':
    main()
