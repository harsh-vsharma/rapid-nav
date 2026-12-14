<div align="center">

# RAPID-NAV

**Reliability-Aware Perception for Intelligent Dynamic Navigation**

*Compute-aware optical flow and lidar–camera fusion that let a Nav2 robot see what moves, not just what is there.*

[![ci](https://github.com/harsh-vsharma/rapid-nav/actions/workflows/ci.yml/badge.svg)](https://github.com/harsh-vsharma/rapid-nav/actions/workflows/ci.yml)
![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy%20%7C%20Lyrical-22314E?logo=ros)
![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic%20%7C%20Jetty-F58113)
![Nav2](https://img.shields.io/badge/Nav2-1.3%20%7C%201.5-0072B2)
![C++ | Python](https://img.shields.io/badge/C%2B%2B%2017%20%7C%20Python%203-555)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img src="docs/media/teaser.gif" width="760" alt="Baseline robot collides with a crossing worker; RAPID-NAV slows and lets the worker pass">

*Same start, same worker. Left: camera flow alone, no speed limit (collision). Right: RAPID-NAV with lidar–camera
fusion and the time-to-collision speed limit (0.34 m clear).*

**[▶ Watch the 2-minute demo reel](docs/media/rapid-nav-reel.mp4)** ·
[full-resolution reel and the 6-minute film](https://github.com/harsh-vsharma/rapid-nav/releases/tag/v1.0)

</div>

---

## Overview

Mobile robots that share a floor with people need to know not only *where* obstacles are but *how they move*. A 2-D
lidar gives positions; dense optical flow from an on-board camera gives image motion directly, but accurate flow
networks cost hundreds of milliseconds per frame on a CPU.

RAPID-NAV is a complete ROS 2 workspace that closes this loop in simulation:

1. **Pay for flow only when the frame needs it.** A frame router runs the cheap FlowNetS on calm frames and switches
   to a warm-started, streaming SEA-RAFT-S only when the cheap flow shows large motion.
2. **Remove the robot's own motion.** Flow, depth and the camera pose at each frame's stamp lift pixels into the map
   frame, so the static world cancels and only independently moving obstacles remain.
3. **Track, fuse and predict.** Camera tracks and lidar clusters are fused in a Kalman filter per obstacle. A Nav2
   costmap layer paints each obstacle's predicted path with an uncertainty-aware cost, and a time-to-collision governor
   limits the speed.
4. **Measure it honestly.** A ladder of hazard sources, from no motion information to ground truth, run across three
   Nav2 controllers, three encounter types and 20 seeded runs per condition, scored on the simulator's ground truth
   with confidence intervals.

<p align="center">
  <img src="docs/media/hero.jpg" width="760" alt="The warehouse arena with the RAPID-NAV robot">
</p>

## Highlights

| | Result |
|---|---|
| **Frame router, MPI-Sintel** | 1.79 px end-point error at 180 ms per pair on an 8-thread CPU, vs 2.03 ± 0.04 px for random routing and 1.73 px for an oracle at the **same compute budget**; about half the cost of running the accurate network on every frame |
| **Frame router, robot camera** | Same accuracy as the oracle (0.46 px) and better than random (0.50 px) at an equal share; 54 % less CPU time than the SEA-RAFT-S stream over a 10 s sequence, with the expensive network called exactly during the turns |
| **Navigation, crossing encounter** | Lidar–camera fusion with the speed governor is collision-free in all 60 runs across DWB, RPP and MPPI; the other sources range from 5 % to 90 % collision-free |
| **Scale of evaluation** | 1,640 seeded closed-loop runs (main matrix + ablations), paired bootstrap intervals, social-navigation metrics, tracking metrics |
| **Engineering** | 10 ROS 2 packages, 3 custom Nav2 plugins in C++ (planner, controller, costmap layer), 234 automated tests, CI on ROS 2 Jazzy and Lyrical from one codebase |

The results also include what did **not** work, stated as plainly as what did: the crossing gain comes mainly from
the speed governor (a lidar-only tracker with the governor is also collision-free), ground-truth velocities help only
one of three controllers, and no configuration solves the crowd encounter. See [Limitations](#limitations).

## How it works

```mermaid
flowchart LR
    subgraph Sensors
        cam[RGB-D camera]
        lidar[2-D lidar]
        imu[IMU + wheel odometry]
    end
    cam --> router["frame router<br/>FlowNetS ⇄ SEA-RAFT-S"]
    router --> ego["ego-motion removal<br/>depth + camera pose"]
    cam -- depth --> ego
    imu --> ekf[EKF] --> ego
    ego --> ctrk[camera tracks]
    lidar --> ltrk[lidar clusters]
    ctrk --> kf["Kalman fusion<br/>χ² gating, reliability σ"]
    ltrk --> kf
    kf --> haz["hazard costmap layer<br/>predicted, uncertainty-aware"]
    kf --> gov[time-to-collision<br/>speed governor]
    lidar --> amcl[AMCL] --> nav
    haz --> nav["Nav2<br/>planner + DWB / RPP / MPPI / DWA"]
    gov --> nav
    nav --> cmd[cmd_vel]
```

| Component | What it does | Package |
|---|---|---|
| Robot and world | xacro differential-drive AMR (RGB-D, IMU, lidar), textured warehouse arena, EKF odometry | `rapid_nav_description`, `rapid_nav_gazebo` |
| Optical flow | Farnebäck, RAFT-Small/Large and the `frame_route` router behind one backend interface; one `FlowFrame` message carries flow, depth, intrinsics and both stamps | `rapid_nav_perception`, `rapid_nav_msgs` |
| Moving-obstacle tracking | ego-motion removal, clustering and tracking (`flow_tracker`); lidar–camera Kalman fusion (`fusion_node`) | `rapid_nav_perception` |
| Hazard layer | Nav2 costmap plugin that paints predicted obstacle positions over 2 s, with uncertainty-scaled risk | `rapid_nav_hazard` (C++) |
| Global planning | our Dijkstra / A* / Theta* planner plugin, compared with NavFn and Smac 2D | `rapid_nav_planner` (C++) |
| Local control | our dynamic window controller, compared with Nav2's DWB, Regulated Pure Pursuit and MPPI | `rapid_nav_controller` (C++) |
| Scenarios and evaluation | scripted movers (crossing, head-on, crowd) with seeded jitter, ground-truth scoring, resumable experiment runner, bootstrap reports, track scorer | `rapid_nav_tools` |
| Flow benchmark | equal-budget router benchmark on MPI-Sintel and robot-camera sequences with exact ground-truth flow | [`bench/flow`](bench/flow/README.md) |

More detail: [architecture](docs/architecture.md) · [perception](docs/perception.md) ·
[hybrid fusion](docs/hybrid.md) · [navigation](docs/navigation.md) · [experiments](docs/experiments.md).

## Quick start

**Requirements:** Ubuntu 24.04 with ROS 2 Jazzy and Gazebo Harmonic (primary), or Ubuntu 26.04 with ROS 2 Lyrical and
Gazebo Jetty. A GPU is optional; PyTorch is needed only for the learned flow backends. Full steps:
[docs/setup.md](docs/setup.md).

```bash
mkdir -p ~/ros_ws && cd ~/ros_ws
git clone https://github.com/harsh-vsharma/rapid-nav.git
cd rapid-nav
sudo rosdep init   # once per machine; skip if already initialised
rosdep update
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

Start the simulation (Gazebo, the robot, odometry and RViz), and drive with the keyboard in a second terminal:

```bash
ros2 launch rapid_nav_bringup sim.launch.py
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Navigate among moving people with the full pipeline, then score a run on ground truth:

```bash
ros2 launch rapid_nav_bringup sim.launch.py navigation:=true scenario:=crossing hazards:=fused rtf:=0.25
ros2 run rapid_nav_tools nav_run --scenario crossing --controller dwb --hazards fused
```

### Launch options

| Argument | Values | Meaning |
|---|---|---|
| `navigation` | `true` / `false` | start AMCL, the planner and controller servers and the BT navigator |
| `planning` | `true` / `false` | the map, AMCL and the planners only (click goals in RViz) |
| `controller` | `dwa` (ours), `dwb`, `rpp`, `mppi` | the local controller |
| `scenario` | `crossing`, `head_on`, `crowd` | scripted moving obstacles |
| `hazards` | `off`, `lidar_kf`, `oracle_static`, `oracle`, `flow`, `fused` | where motion information comes from: none, lidar tracks, ground truth, camera flow, or fused |
| `perception` / `flow_backend` | `true` / `farneback`, `raft_small`, `raft_large`, `frame_route` | run the flow node with a chosen backend |
| `rtf` | e.g. `1.0`, `0.25` | simulation speed; lower it on a CPU so the flow network keeps up |

A one-page command reference is in [docs/sim-guide.md](docs/sim-guide.md); the step-by-step test procedure is in
[docs/sim-checks.md](docs/sim-checks.md). Without a native ROS 2 install, [`scripts/dev.sh`](scripts/dev.sh) builds and
tests everything in an optional Docker image ([docs/development.md](docs/development.md)).

## Reproducing the experiments

- **Navigation matrices:** `scripts/dev.sh experiment <matrix>` runs every cell in a fresh simulation (resumable), and
  `experiment_report` writes the tables, paired bootstrap comparisons and plots. Matrices, hazard profiles and
  ablations are described in [docs/experiments.md](docs/experiments.md).
- **Flow router benchmark:** the protocol, variants and commands for MPI-Sintel and the robot-camera set are in
  [bench/flow/README.md](bench/flow/README.md).

## Repository layout

```
src/
  rapid_nav_description/   robot model (xacro): chassis, RGB-D camera, IMU, lidar
  rapid_nav_gazebo/        arena worlds, textures, ros_gz bridge
  rapid_nav_bringup/       launch files: simulation, perception, navigation, scenarios
  rapid_nav_msgs/          FlowFrame, TrackedObstacle(Array)
  rapid_nav_perception/    flow backends, frame router, flow_tracker, fusion_node
  rapid_nav_hazard/        velocity-aware Nav2 costmap layer (C++)
  rapid_nav_planner/       grid planner plugin: Dijkstra, A*, Theta* (C++)
  rapid_nav_controller/    dynamic window controller plugin (C++)
  rapid_nav_navigation/    maps, Nav2 parameters, behaviour tree
  rapid_nav_tools/         checks, scenario driver, nav_run scoring, experiment runner and reports
bench/flow/                optical flow router benchmark
docs/                      design notes, guides and media
docker/, scripts/          optional Docker image and dev.sh for build and test
prototypes/                early reference code (not built)
```

## Limitations

- All results are from simulation, in one arena, with rigid textured walkers.
- No combination of hazard source and controller solves the crowd encounter; the governor slows the robot while
  surrounding movers keep approaching.
- The tracker produces 1–2 false tracks per second and frequent identity switches in crowds.
- On a GPU every flow network is fast enough, so the router's benefit is specific to CPU-class hardware. The
  closed-loop camera runs used a GPU; a closed-loop CPU-only evaluation is future work.

## Team

**Harsh Vardhan Sharma** ([@harsh-vsharma](https://github.com/harsh-vsharma)), Rishi Atreya, Kamalesh Kumar B,
Jaspinder Kaur.

Developed for AR522 Robot Vision and AR511 Autonomous Mobile Robots at the Centre for Artificial Intelligence and
Robotics (CAIR), IIT Mandi. A paper on the frame router and the evaluation is in preparation.

## Acknowledgements

RAPID-NAV builds on [ROS 2](https://docs.ros.org), [Nav2](https://nav2.org), [Gazebo](https://gazebosim.org) and
[robot_localization](https://github.com/cra-ros-pkg/robot_localization). The flow networks are
[FlowNetS](https://github.com/ClementPinard/FlowNetPytorch) (MIT), [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT)
(BSD-3-Clause, vendored with its licence) and RAFT from torchvision; the router benchmark uses
[MPI-Sintel](http://sintel.is.tue.mpg.de).

## License

[MIT](LICENSE).
