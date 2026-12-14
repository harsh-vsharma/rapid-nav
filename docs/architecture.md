# Architecture

This document describes the design of the system: what each part does and how the parts connect. Details,
parameters and results are in the linked documents.

## Pipeline

1. **Sensors.** A simulated differential-drive robot with an RGB-D camera (640×480, 30 Hz, metric depth), an IMU
   (200 Hz), a 360° 2-D lidar (10 Hz) and wheel odometry. A robot_localization EKF fuses the wheel odometry and the
   IMU; AMCL localises the robot on a known map with the lidar ([robot.md](robot.md)).

2. **Optical flow.** A flow node computes dense flow between consecutive camera frames with one of several backends
   behind one interface: Farnebäck (always available), RAFT-Small/Large, or `frame_route`, which runs FlowNetS on
   calm frames and switches to a warm-started SEA-RAFT-S stream when the cheap flow shows large motion
   ([perception.md](perception.md)).

3. **Ego-motion removal.** Each pixel is lifted to a 3-D point at both frame times with the depth, and both points
   are moved into the map frame with the camera pose at their own stamps. The robot's own motion cancels for the
   static world; what still moves is an independently moving obstacle.

4. **Tracks.** The moving points are grouped into obstacles and tracked, giving a position, a velocity and a radius
   per obstacle (`flow_tracker`). In the hybrid mode a Kalman filter per obstacle fuses these camera tracks with lidar
   clusters, with χ² gating and an uncertainty that grows when the flow is unreliable ([hybrid.md](hybrid.md)).

5. **Hazards.** A Nav2 costmap layer paints each obstacle's predicted positions over the next 2 s, with a cost that
   falls with prediction time and, in the hybrid mode, spreads with the prediction's uncertainty. A time-to-collision
   speed governor slows the robot when a collision is predicted within 3 s.

6. **Navigation.** Nav2 with our grid planner plugin (Dijkstra, A*, Theta*) or Nav2's planners, and our dynamic
   window controller or Nav2's DWB, Regulated Pure Pursuit or MPPI, all unmodified apart from the costmap layer and
   the speed limit ([navigation.md](navigation.md)).

7. **Evaluation.** Scripted moving obstacles (crossing, head-on, crowd) meet the robot reproducibly; every run is
   scored on the simulator's ground truth (collisions, clearance, success, time, social-zone metrics), repeated with
   seeds and summarised with bootstrap intervals ([experiments.md](experiments.md)). The flow router is benchmarked
   separately on MPI-Sintel and on robot-camera sequences with exact ground-truth flow ([bench/flow](../bench/flow/README.md)).

The hazard source is chosen at launch, from no motion information to ground truth: `off` (Nav2's obstacle layer
only), `lidar_kf` (lidar tracks), `oracle_static` and `oracle` (true positions and velocities), `flow` (camera only)
and `fused` (lidar and camera, with the governor).

## Perception

The flow node (`rapid_nav_perception`) computes the optical flow between consecutive RGB frames and attaches
the depth image nearest in time to the second one. Two backends are built behind one interface, and the launch argument `flow_backend` selects one:

- `farneback`: OpenCV's dense Farnebäck flow on grey images; no weights; always available.
- `raft_small`, `raft_large`: torchvision's RAFT; needs PyTorch, which is optional. Without it the node runs Farnebäck
  and says so in one warning.
- `frame_route`: whole-frame routing between FlowNetS (calm frames) and streaming SEA-RAFT-S (fast frames, and the
  pair at motion onset); needs PyTorch and two checkpoints. The message's `backend` field names the network that ran.

Each result is one `rapid_nav_msgs/FlowFrame`: the flow (`32FC2`), the depth resized to the flow size, the camera
intrinsics scaled to that size, both stamps, the backend that ran and the compute latency. The tracker that follows
subscribes to that message alone. Details, parameters and the PyTorch installation are in
[perception.md](perception.md).

## Frames

The robot's frames match the frame table in [robot.md](robot.md):

```
odom → base_footprint → base_link → { camera_link → camera_optical_frame,
                                      imu_link, lidar_link, turret_link,
                                      left_wheel_link, right_wheel_link,
                                      front_caster_link, rear_caster_link }
```

`odom → base_footprint` comes from one publisher only: the robot_localization EKF by default, or the simulator's
differential-drive transform with `odom_tf:=wheel`. The `map → odom` transform comes from AMCL.

## Navigation

The global side (details in [navigation.md](navigation.md)):

- **Map.** Two occupancy maps (the arena and a maze) are generated from the arena's geometry and a fixed maze and
  served by `map_server`.
- **Localisation.** AMCL, on the laser scan, publishes `map → odom`; `odom → base_footprint` is unchanged.
- **Global costmap.** The static map, inflated by the robot radius (0.25 m) out to 0.55 m.
- **Planner server.** Nav2's planner server with seven planners selected by `planner_id`: our four (A*, A* with
  smoothing, Dijkstra and Theta*, one plugin, `rapid_nav_planner/GridPlanner`) and three from Nav2 for comparison.

The local side (details in [navigation.md](navigation.md)):

- **Local costmap.** Rolling, 4 × 4 m in `odom`, from the lidar, with the inflation layer.
- **Controller server.** One controller under the id `FollowPath`, chosen at launch: our dynamic window approach
  (`rapid_nav_controller::DwaController`, the library `dwa_core` has no ROS dependency), Nav2's DWB, Regulated Pure
  Pursuit or MPPI. The velocity commands go to `/cmd_vel` as `Twist`, the message the simulation's bridge takes.
- **Behaviour server.** Spin, back up, drive on heading and wait, used by the recovery branch of the tree.
- **BT navigator.** `navigate_rapid.xml` (a copy of Nav2's tree, with our planner as the default) runs each goal:
  replanning once a second, following the path, and recovering.
- **Goal runs.** `nav_run` sends the scenario's goals and scores them on the simulator's ground truth, not on the wheel
  odometry.

The simulation side of the moving obstacles (details in [navigation.md](navigation.md)):

- **Obstacles.** Movable bodies (a person cylinder, a cart box) spawned into the arena by `obstacle_driver`. Gazebo's
  velocity-control system moves each at the commanded velocity, and its odometry-publisher system publishes the true
  pose; `ros_gz_bridge` carries both topics (`/model/<name>/cmd_vel`, `/model/<name>/odometry`).
- **Driver.** `obstacle_driver` follows each obstacle's scripted path, starts it when `nav_run` announces its goal on
  `/scenario/goal` (and the robot is close enough, when the scenario says so), and publishes `/scenario/ready` and the
  RViz markers `/scenario/obstacles`.
- **Ground truth only for scoring, and the named oracle.** The obstacles' true poses are read by `nav_run` and RViz,
  and by one node of the stack, `oracle_obstacles`, which runs only with `hazards:=oracle` or `hazards:=oracle_static`.
  With `hazards:=off` the stack sees the obstacles only as lidar geometry, which is the baseline.

The hazard layer (details in [navigation.md](navigation.md)):

- **Tracked obstacles.** `rapid_nav_msgs/TrackedObstacleArray` on `/obstacles/tracked`: position, velocity and radius of
  each tracked obstacle in the map frame. Any velocity source publishes it: the oracle (`hazards:=oracle`), the camera-based tracker (`hazards:=flow`), or the
  fusion node with lidar tracks alone (`hazards:=lidar_kf`) or lidar and camera fused (`hazards:=fused`, see [hybrid.md](hybrid.md)).
- **Hazard layer.** `rapid_nav_hazard::HazardLayer`, a Nav2 costmap layer (prediction core `hazard_core` without ROS
  dependency) in the global and the local costmap, after the inflation layer: it paints each obstacle's predicted
  positions over 2 s with a cost that falls with prediction time, at most 252.
- **Camera-based source.** `flow_tracker` (package `rapid_nav_perception`) subscribes to the `FlowFrame`s, which carry
  the flow and the depth of both frames. It lifts each pixel to a 3-D point at both times, moves both points into `map`
  with the camera pose at their own stamps (so the robot's motion cancels for the static world), keeps the points that
  still move, groups them into obstacles, tracks them and publishes `TrackedObstacleArray` with `source: flow`. It runs
  only with `hazards:=flow`; the simulation then runs slower (`rtf`, default 1.0) so that the flow network keeps up. How
  it works and how well: [perception.md](perception.md).
