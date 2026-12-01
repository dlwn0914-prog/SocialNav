# Reproducing Crowd-FM (Sec. "Reproducing and critiquing Crowd-FM" of the paper)

Harness for re-running the closed-loop benchmark of Crowd-FM (Singha et al., arXiv:2602.06698) with the authors'
code and checkpoints, and for extracting its candidates offline on Grand Central scenes (used by Q3,
`utils/generator_comparison.py`). The upstream code is not copied here (its package license is still `TODO`); use
[Smart-Wheelchair-RRC/crowd-fm](https://github.com/Smart-Wheelchair-RRC/crowd-fm) at commit `7313e2d`.

## Status

| What | Result |
|---|---|
| Offline pipeline (flow model + scoring function + PRIEST) on 900 GC scenes | reproduced; candidates feed Q3 |
| Closed-loop benchmark, Freiburg, 35 agents, `full` config | 4 of 15 planned runs: 2 reached the goal (paper: 0.80 success over 15 runs); `results/freiburg_35_full.csv` |
| Cumberland, `cost` configuration (Tables II, V) | not run: the container was terminated (operator error) and a host driver mismatch prevented restarting GPU containers |

`python3 analyze.py` prints the comparison with the paper (Wilson 95% intervals; wall-clock and simulation time).

## Files

| File | Purpose |
|---|---|
| `repro_benchmark.py` | benchmark runner: restartable (one CSV row per run), per-run timeout, simulation time, closest pedestrian; kills only its own Gazebo server |
| `run.sh`, `run_all.sh` | one configuration / all configurations (inside the container, ROS master 11411, Gazebo master 11445) |
| `pedsim_nav_headless.launch` | upstream `pedsim_nav.launch` without gzclient / rviz |
| `cleanup.sh` | kills the processes of this stack only (identified by the Gazebo master port in their environment) |
| `probe.sh` | checks that `/scan`, `/odom` and the `map -> base_footprint` TF exist after launch |
| `contact_logger.sh` | logs what the bumper touches (read-only), for the unexplained bumper collisions |
| `extract_real_candidates.py` | runs Crowd-FM's flow model, scorer and PRIEST on scenario JSON files and dumps the refined candidates |
| `analyze.py` | summary against the paper's Tables I/II/V |

## Setup notes (problems we had to fix)

1. **No odometry.** The container lacks `libgazebo_ros_kobuki.so`. Build only that plugin in an overlay:
   `kobuki_desktop` (branch `melodic`) into `kobuki_ws/src`, then
   `catkin_make -DCATKIN_WHITELIST_PACKAGES=kobuki_gazebo_plugins`; `run.sh` adds `kobuki_ws/devel/lib` to `LD_LIBRARY_PATH`.
2. **AMCL pose becomes NaN after a respawn.** The runner publishes `/initialpose` at every episode.
3. **Hangs when Gazebo stops.** `rospy.sleep` waits on `/clock`; the runner waits on wall time and launches roslaunch as a
   subprocess it can kill.
4. **Planner crashes when the simulation clock resets** (`ROSTimeMovedBackwardsException`). A fresh planner per episode:
   `git show 7313e2d:src/ros_interface.py > ros_interface_upstream.py`, started with `python -u`.
5. **Goal reached logged as a collision.** The planner publishes `/reached_goal`; the runner counts it as success.

The upstream benchmark measures time in wall-clock seconds; Gazebo ran at about 0.75x real time here, so both are logged.
