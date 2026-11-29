# Experiments

One run per cell, as in the first results of the navigation stages, says little: head-on and crossing encounters end
near zero clearance and differ from run to run. The experiment tools repeat every cell in a fresh simulation and report
the spread and the uncertainty.

## The matrices

Matrix files are in `src/rapid_nav_tools/config/experiments/`. A file names the scenarios, controllers, hazard
configurations, the number of repeats, the simulation speed (`rtf`) and a seed.

| matrix | what | runs | speed |
|---|---|---|---|
| `pilot` | `crossing` x `dwb` x `off`, `oracle` x 2 repeats; checks the tools | 4 | RTF 1 |
| `m1` | geometry against knowing the motion: `crossing`, `head_on`, `crowd` x `dwa`, `dwb`, `rpp` x `off`, `oracle_static`, `oracle` x 5 repeats | 135 | RTF 1 |
| `m2` | vision: the same scenarios x `dwb` x `off`, `oracle`, `flow` x 5 repeats; `track_check` runs on every `flow` run | 45 | RTF 0.25 |
| `m4` | the main comparison: `crossing`, `head_on`, `crowd` x `dwb`, `rpp`, `mppi` x `off`, `lidar_kf`, `oracle_static`, `oracle`, `flow`, `fused` x 10 jittered repeats; flow on `frame_route`, CUDA | 540 | RTF 1 |
| `m5` | ablations: `crossing`, `crowd` x `dwb`, `mppi` x `fused`, `fused_const_sigma`, `fused_no_gov`, `lidar_kf_gov`, `oracle`, `oracle_h0`, `oracle_h1` x 10 jittered repeats; same flow setup | 280 | RTF 1 |

Quote `off` in a matrix file (`"off"`): unquoted, YAML reads it as a boolean.

**Optional keys.** `flow_backend` (default `raft_small`) and `flow_device` (default `auto`) choose the flow node of the
camera sources; `jitter` (default `false`) varies the scenario per repeat (below). A matrix without them runs exactly
as before.

**Hazard profiles.** A hazards entry is either a value of `hazards:=` (`off`, `oracle`, `oracle_static`, `flow`,
`fused`, `lidar_kf`, `lidar_kf_gov`) or a profile, a value plus the switch of one ablation:

| profile | launch | ablation |
|---|---|---|
| `fused_const_sigma` | `hazards:=fused sigma_mode:=constant` | every camera track gets σ_p 0.10 m, σ_v 0.25 m/s instead of the reliability-scaled spread |
| `fused_no_gov` | `hazards:=fused governor:=false` | no time-to-collision governor |
| `oracle_h0` | `hazards:=oracle hazard_horizon:=0.0` | no prediction: the hazard layer paints the current positions only |
| `oracle_h1` | `hazards:=oracle hazard_horizon:=1.0` | a 1 s prediction horizon instead of 2 s |
| `lidar_kf_gov` | `hazards:=lidar_kf_gov` | the lidar-only tracker with the governor |

A profile's bundles and its index rows carry the profile's name, so the report compares it like any other configuration.

**Jitter.** With `jitter: true` every run gets a scenario seed from the matrix seed, the scenario and the repeat
(`sha256`), so all controllers and configurations of one repeat meet the same scenario (the pairs stay paired) while
the repeats differ. The seed goes to the launch (`scenario_seed:=`) and to `nav_run`; with it every moving obstacle's
speed is multiplied by its own draw from U(0.85, 1.15) (at most 1.0 m/s) and a start trigger with a distance
(`robot_within`, only in `crossing`) moves by U(-0.3, 0.3) m. The drawn values are written to `results.json`
(`scenario_seed`, `jitter`), and the validity checks use them.

**Order.** The repeats are the outer loop. Inside each repeat the cells are shuffled with the file's seed, so a slow
drift of the machine (heat, other load) spreads over all configurations instead of favouring one. A matrix with more
repeats starts with the same order as one with fewer.

## Running

Docker must be running (`docker desktop start`). From the repository root:

```bash
scripts/dev.sh experiment pilot      # or m1, m2, or the path of a matrix file
```

Each run is one container with a fresh simulation (`nav-smoke`, or `track-smoke` for `flow` runs of a matrix with
`track_check: true`). The bundle is moved to `experiments/<name>/` (not tracked by git) and a line is added to
`experiments/<name>/index.csv`: scenario, controller, hazards, repeat, bundle, exit code, wall time, valid.

- **Resume.** Run the same command again: runs with exit code 0 and a bundle are skipped.
- **Stop.** Ctrl+C, or `touch experiments/<name>/STOP`: the runner ends after the current run.
- **Failures.** A run that fails (non-zero exit, no bundle, or longer than three times its expected wall time) is
  retried once. A second failure stays in `index.csv` with its exit code and the runner moves on; the run is retried
  by a later restart only if it was tried less than twice.
- **Disk.** The runner stops cleanly when `/` has less than 3 GiB free (`MIN_FREE_GIB` changes the limit).

Time: one run takes about 2 to 7 minutes of wall time at RTF 1 in Docker on the development Mac (runs where the robot
waits or recovers are the longest), and about 1/RTF times that at a lower speed. M1 therefore needs several hours and
M2 about ten. Natively the runs need the same simulated time; with a GPU and more cores they are faster.

## The report

```bash
uv run --with numpy --with pyyaml --with pillow \
    env PYTHONPATH=src/rapid_nav_tools python -m rapid_nav_tools.experiment_report experiments/pilot/
```

or `ros2 run rapid_nav_tools experiment_report experiments/pilot/` in the built workspace. It writes `report.md`,
`cells.csv`, `pairs.csv` and the plots next to the results (`--out` chooses another folder). It also works on a matrix
that is only partly done: each cell shows its own n.

**What a run is.** Success: every goal reached, on the simulator's ground truth. Collisions: the number of collision
episodes. Minimum clearance: the smallest distance between the robot's body and a moving obstacle over the run, in
metres; negative means overlap. Time: the mean time per goal. A run counts as *valid* only if the scenario played out as
scripted (the validity rows of the bundle all pass); invalid runs are left out of the statistics and listed per cell.

**Social navigation metrics.** Every run's `results.json` also holds, from ground truth: the path length (m), the time
(sim s), the minimum centre-to-centre distance to any person (the walkers, not the cart), the time in the intimate zone
(body-to-body clearance below 0.45 m), the time in the personal zone (centre distance below 1.2 m) and the path
irregularity (the robot's total heading change per metre of path, rad/m). They are stored per goal and for the whole run
(`social`). The report adds a table per cell (mean and standard deviation, and the share of runs that never entered the
intimate zone with its Wilson interval) and the paired differences of each metric. Bundles from before these metrics
parse as before; the social tables appear only when bundles have them.

**Per cell.** Success rate and collision-free rate (runs with no collision) with Wilson 95 % intervals; mean and
standard deviation of collisions, minimum clearance and time; the median clearance.

**Paired differences.** Within a scenario and controller, two configurations A and B are compared run by run: the runs
with the same repeat number are a pair. The tables give the mean of A minus B for the minimum clearance (positive means
A kept more distance) and for collisions (negative means A had fewer), with a bootstrap 95 % interval of that mean
(10 000 resamples of the paired differences, percentile method, seed 7). With fewer than 3 valid pairs the table says
"too few pairs". The pooled table does the same over all scenarios of a controller.

There are no p-values. The tables read an interval in words: "the interval excludes zero" means the data point to a
difference in that direction, "includes zero" means they do not separate the two configurations. With fewer than 10 pairs a percentile bootstrap interval is too narrow; read
"excludes zero" on few pairs as a hint, not a finding (the tables mark such readings "(few pairs)"). With 5 repeats the
intervals are an account of the spread, not a test.

**Plots.** Per scenario, the minimum clearance of every valid run (dots) and the mean (bar) per controller and
configuration, with a red line at zero, and the collision episodes in the same layout.
