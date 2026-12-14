"""
Fused obstacle tracks: lidar clusters and camera tracks in one Kalman filter per obstacle.

Subscribes to /scan (points moved to the odom frame with TF at the scan stamp, then to the map
frame with the latest map <- odom, which AMCL publishes late; a scan waits in a queue until
odom is known at its stamp and is dropped after scan_max_wait), to the static map
(/map, transient local) and to the camera tracks (/obstacles/flow, from flow_tracker with
uncertainty on). Each measurement updates the filter at its own stamp (fusion.py). The confirmed
tracks are published at a fixed rate on /obstacles/tracked with the source given by the
parameter `source` ('fused' by default; 'lidar_kf' when the node runs without camera tracks),
predicted to the time of the message, with their position and velocity sigmas.
"""

import collections
import sys
import time

from nav_msgs.msg import OccupancyGrid
import numpy as np
from rapid_nav_msgs.msg import TrackedObstacle, TrackedObstacleArray
from rapid_nav_perception import fusion
from rapid_nav_perception.flow_tracker import matrix_of, stamp_seconds
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

REPORT_PERIOD_S = 5.0
OCCUPIED = 65  # map value (0..100) from which a cell is occupied (map_server occupied_thresh 0.65)


class FusionNode(Node):
    """Run the fusion filter on the lidar and the camera tracks and publish the fused tracks."""

    DEFAULTS = {
        'rate': 10.0, 'link': fusion.LINK, 'min_points': fusion.MIN_POINTS,
        'static_clearance': fusion.STATIC_CLEARANCE, 'q': fusion.Q_ACCEL,
        'lidar_sigma': fusion.LIDAR_SIGMA, 'gate': fusion.GATE, 'confirm': fusion.CONFIRM,
        'max_age': fusion.MAX_AGE, 'init_velocity_sigma': fusion.INIT_VELOCITY_SIGMA,
        'max_range': 8.0, 'tf_timeout': 0.1, 'scan_max_wait': 0.3,
    }

    def __init__(self):
        """Declare the parameters, set up TF, the subscriptions and the publishing timer."""
        super().__init__('fusion_node')
        for name, value in self.DEFAULTS.items():
            self.declare_parameter(name, value)
        self.declare_parameter('target_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('topic', '/obstacles/tracked')
        self.declare_parameter('flow_topic', '/obstacles/flow')
        self.declare_parameter('source', 'fused')
        self.p = {name: self.get_parameter(name).value for name in self.DEFAULTS}
        self.target = self.get_parameter('target_frame').value
        self.odom = self.get_parameter('odom_frame').value
        self.fusion = fusion.Fusion(self.p['q'], self.p['lidar_sigma'], self.p['gate'],
                                    int(self.p['confirm']), self.p['max_age'],
                                    self.p['init_velocity_sigma'])
        self.grid = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self, spin_thread=True)
        self.pub = self.create_publisher(
            TrackedObstacleArray, self.get_parameter('topic').value, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(TrackedObstacleArray, self.get_parameter('flow_topic').value,
                                 self.on_flow, 10)
        self.create_timer(1.0 / float(self.p['rate']), self.publish)
        self.counts = {'scans': 0, 'no_map': 0, 'ok': 0, 'tf_wait': 0, 'tf_stale': 0,
                       'no_tf': 0, 'clusters': 0, 'flow': 0, 'flow_tracks': 0}
        self.pending = collections.deque()
        self.last_report = time.monotonic()

    def on_map(self, msg):
        """Keep the static map as a mask of the cells near an occupied cell."""
        info = msg.info
        data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
        self.grid = fusion.StaticGrid(data >= OCCUPIED, info.origin.position.x,
                                      info.origin.position.y, info.resolution,
                                      float(self.p['static_clearance']))
        self.get_logger().info('fusion_node: static map {} x {} at {} m'.format(
            info.width, info.height, info.resolution))

    def lookup(self, target, source, stamp):
        """Return the matrix target <- source at the stamp (Time() = latest), or None."""
        try:
            t = self.buffer.lookup_transform(
                target, source, stamp, timeout=Duration(seconds=float(self.p['tf_timeout'])))
        except TransformException as e:
            self.get_logger().warn('fusion_node: no TF {} <- {}: {}'.format(target, source, e),
                                   throttle_duration_sec=10.0)
            return None
        return matrix_of(t.transform)

    def scan_pose(self, msg):
        """
        Return the matrix target <- scan frame for a scan whose odom pose is known, or None.

        The scan goes to odom at its stamp (odom <- base is fresh, the lidar is static), then to
        the target with the latest target <- odom: AMCL publishes map -> odom late, so the exact
        stamp would often need extrapolation.
        """
        odom_scan = self.lookup(self.odom, msg.header.frame_id, self.stamp_of(msg))
        if odom_scan is None:
            return None
        target_odom = self.lookup(self.target, self.odom, Time())
        return None if target_odom is None else compose(target_odom, odom_scan)

    def stamp_of(self, msg):
        """Return the message stamp as a Time on the node's clock."""
        return Time.from_msg(msg.header.stamp, clock_type=self.get_clock().clock_type)

    def scan_points(self, msg):
        """Return the scan's valid points (N, 2) in the target frame, or None without TF."""
        pose = self.scan_pose(msg)
        if pose is None:
            return None
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + msg.angle_increment * np.arange(ranges.shape[0])
        top = min(float(msg.range_max), float(self.p['max_range']))
        ok = np.isfinite(ranges) & (ranges > msg.range_min) & (ranges < top)
        r, a = ranges[ok], angles[ok]
        local = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r), np.ones_like(r)])
        return (pose @ local)[:2].T

    def on_scan(self, msg):
        """Queue the scan until odom <- scan frame is known at its stamp, then process it."""
        self.counts['scans'] += 1
        if self.grid is None:
            self.counts['no_map'] += 1
            return
        self.pending.append([msg, False])
        self.drain()

    def drain(self):
        """Process the queued scans whose odom pose is known; drop the stale ones (no waiting)."""
        now = self.get_clock().now()
        while self.pending:
            entry = self.pending[0]
            msg = entry[0]
            ready = self.buffer.can_transform(self.odom, msg.header.frame_id, self.stamp_of(msg))
            age = (now - self.stamp_of(msg)).nanoseconds * 1e-9
            action = queue_action(ready, age, float(self.p['scan_max_wait']))
            if action == 'wait':
                if not entry[1]:
                    entry[1] = True
                    self.counts['tf_wait'] += 1
                return
            self.pending.popleft()
            if action == 'stale':
                self.counts['tf_stale'] += 1
                continue
            self.process_scan(msg)

    def process_scan(self, msg):
        """Cluster the scan points off the static map and update the filter."""
        points = self.scan_points(msg)
        if points is None:
            self.counts['no_tf'] += 1
            return
        self.counts['ok'] += 1
        clusters = fusion.lidar_clusters(points, self.grid, float(self.p['link']),
                                         int(self.p['min_points']))
        self.counts['clusters'] += len(clusters)
        self.fusion.update_lidar(clusters, stamp_seconds(msg.header.stamp))

    def on_flow(self, msg):
        """Update the filter with the camera tracks (map frame) at their stamp."""
        if msg.header.frame_id != self.target:
            self.get_logger().warn(
                'fusion_node: camera tracks in {}, expected {}'.format(
                    msg.header.frame_id, self.target), throttle_duration_sec=5.0)
            return
        self.counts['flow'] += 1
        self.counts['flow_tracks'] += len(msg.obstacles)
        obstacles = [{'x': o.position.x, 'y': o.position.y, 'vx': o.velocity.x,
                      'vy': o.velocity.y, 'position_sigma': o.position_sigma,
                      'velocity_sigma': o.velocity_sigma} for o in msg.obstacles]
        self.fusion.update_flow(obstacles, stamp_seconds(msg.header.stamp))

    def publish(self):
        """Publish the confirmed tracks predicted to now (an empty array when there are none)."""
        self.drain()
        now = self.get_clock().now()
        out = TrackedObstacleArray()
        out.header.stamp = now.to_msg()
        out.header.frame_id = self.target
        out.source = str(self.get_parameter('source').value)
        for tr in self.fusion.confirmed(now.nanoseconds * 1e-9):
            o = TrackedObstacle()
            o.id = tr['id']
            o.position.x, o.position.y = tr['x'], tr['y']
            o.velocity.x, o.velocity.y = tr['vx'], tr['vy']
            o.radius = float(tr['radius'])
            o.confidence = float(tr['confidence'])
            o.position_sigma = float(tr['position_sigma'])
            o.velocity_sigma = float(tr['velocity_sigma'])
            out.obstacles.append(o)
        self.pub.publish(out)
        self.report(len(out.obstacles))

    def report(self, published):
        """Log the counters once per period."""
        now = time.monotonic()
        if now - self.last_report < REPORT_PERIOD_S:
            return
        self.last_report = now
        c = self.counts
        self.get_logger().info(
            'fusion_node: scans={} no_map={} ok={} tf_wait={} tf_stale={} no_tf={} '
            'lidar_clusters={} flow_msgs={} flow_tracks={} tracks={} published={}'.format(
                c['scans'], c['no_map'], c['ok'], c['tf_wait'], c['tf_stale'], c['no_tf'],
                c['clusters'], c['flow'], c['flow_tracks'],
                len(self.fusion.tracks), published))


def queue_action(ready, age, max_wait):
    """Return what to do with the oldest queued scan: 'process', 'stale' or 'wait'."""
    if ready:
        return 'process'
    return 'stale' if age > max_wait else 'wait'


def compose(target_middle, middle_source):
    """Return the 4 x 4 matrix target <- source from target <- middle and middle <- source."""
    return np.asarray(target_middle) @ np.asarray(middle_source)


def main(args=None):
    """Run the node until shut down."""
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
