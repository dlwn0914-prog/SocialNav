#!/usr/bin/env python3
"""Reproduction of the Crowd-FM closed-loop benchmark (Singha et al., ICRA 2026,
Tables I/II/V) with the authors' public code and checkpoints.

Differences from src/crowd_fm/benchmark/benchmark.py (kept as is):
  - only the Gazebo server started by THIS script is killed (the upstream
    harness runs `killall -9 gzserver`, which would take down any other
    simulation on the machine)
  - headless launch (no rviz / gzclient)
  - a timeout per run (the paper gives none): not reaching the goal within
    --timeout s counts as a failure
  - the closest pedestrian distance is logged from /track_ped (robot frame);
    the paper reports no collision metric, the bumper flag is kept as in
    upstream
  - world, scene file (number of agents), number of runs and the planner
    configuration are arguments; results are appended per run (resumable)

Configurations (ros_interface.launch flags):
  full     scoring function + PRIEST refinement + cost guidance (Crowd-FM)
  cost     hand-designed cost function instead of the scoring function (Table V)
  vanilla  no scoring function, no PRIEST refinement, cost guidance (Table III)

Run inside the crowd_fm_dev container with its own ROS / Gazebo master ports:
  ROS_MASTER_URI=http://localhost:11411 GAZEBO_MASTER_URI=http://localhost:11445 \
  python repro/repro_benchmark.py --world freiburg --agents 35 --runs 15 --config full
"""
import argparse
import csv
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rospy
from std_msgs.msg import Empty
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from kobuki_msgs.msg import SensorState
from nav_msgs.msg import Odometry
from pedsim_msgs.msg import TrackedPersons

WS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(WS, "src", "crowd_fm", "benchmark"))
from world_configs.constants import WORLD_params, Worlds, Launch_Args  # noqa: E402

SCENES = {("freiburg", 25): "freiburg/freiburg_25.xml", ("freiburg", 35): "freiburg/freiburg_35.xml",
          ("cumberland", 25): "cumberland/cumberland_25.xml", ("cumberland", 35): "cumberland/cumberland_35.xml"}
CONFIGS = {"full": dict(use_scoring_function=True, use_priest_refinement=True, use_cost_guidance=True),
           "cost": dict(use_scoring_function=False, use_priest_refinement=True, use_cost_guidance=True),
           "vanilla": dict(use_scoring_function=False, use_priest_refinement=False, use_cost_guidance=True)}
FIELDS = ["run", "start_x", "start_y", "goal_x", "goal_y", "reached_goal", "collision", "timeout",
          "average_velocity", "path_length", "trajectory_time", "sim_time", "goal_dist_end", "min_ped_dist"]


def gz_pids():
    """gzserver processes of THIS stack: identified by our Gazebo master port in their environment."""
    out = subprocess.getoutput("pgrep -x gzserver")
    mine = set()
    for p in (out.split() if out.strip() else []):
        try:
            env = open(f"/proc/{p}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        if f"GAZEBO_MASTER_URI={os.environ.get('GAZEBO_MASTER_URI', '')}".encode() in env:
            mine.add(int(p))
    return mine


class Repro:
    def __init__(self, args):
        self.args = args
        self.goal_threshold = 0.5
        self.vel_topic = "/benchmark_vel"
        self.processes = {}
        self.pub_goal = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
        self.pub_vel = rospy.Publisher("/mobile_base/commands/velocity", Twist, queue_size=10)
        self.pub_init = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1, latch=True)
        self.active = False
        self.reset()
        rospy.Subscriber("/mobile_base/sensors/core", SensorState, self.on_sensor)
        rospy.Subscriber("/subgoal", PoseStamped, self.on_subgoal)
        rospy.Subscriber("/reached_goal", Empty, self.on_planner_reached)  # planner: final goal within 0.5 m
        rospy.Subscriber(self.vel_topic, Twist, self.on_planner_vel)
        rospy.Subscriber("/odom", Odometry, self.on_odom)
        rospy.Subscriber("/track_ped", TrackedPersons, self.on_peds)

    def reset(self):
        self.collision = False
        self.reached_goal = False
        self.lin_vel = 0.0
        self.pos, self.vel = [], []
        self.min_ped = float("inf")
        self.goal_dist = float("nan")

    # callbacks
    def on_sensor(self, msg):
        if msg.bumper > 0 and self.active and self.lin_vel > 0.0:
            self.collision = True

    def on_subgoal(self, msg):
        self.goal_dist = math.hypot(msg.pose.position.x, msg.pose.position.y)
        if self.goal_dist <= self.goal_threshold:
            self.reached_goal = True

    def on_planner_reached(self, _):
        if self.active:
            self.reached_goal = True

    def on_planner_vel(self, msg):
        if self.active:
            self.lin_vel = msg.linear.x
            self.pub_vel.publish(msg)

    def on_odom(self, msg):
        if self.active:
            self.pos.append([msg.pose.pose.position.x, msg.pose.pose.position.y])
            self.vel.append(msg.twist.twist.linear.x)

    def on_peds(self, msg):
        if self.active and msg.tracks:
            d = min(math.hypot(t.pose.pose.position.x, t.pose.pose.position.y) for t in msg.tracks)
            self.min_ped = min(self.min_ped, d)

    # all waits use wall time: /clock stops while Gazebo is down and restarts from 0 with each episode

    # process handling
    def start(self, name, launch_file, args):
        # roslaunch as a child process in its own process group: ROSLaunchParent.shutdown() can hang for good
        arg_list = [f"{k}:={v}" for k, v in args.items()]
        self.processes[name] = subprocess.Popen(["roslaunch", launch_file] + arg_list, start_new_session=True,
                                                stdout=self.launch_log, stderr=subprocess.STDOUT)

    def stop(self, name, wait=3.0):
        if name in self.processes:
            proc = self.processes.pop(name)
            try:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(wait)

    def start_planner(self, max_wait=900):
        """Start the planner and wait until it has warmed up (torch.compile, JAX) on live input."""
        n_ready = open(self.planner_log, errors="ignore").read().count("Planner Warmed and Ready") \
            if os.path.isfile(self.planner_log) else 0
        self.interface = subprocess.Popen(self.planner_cmd, stdout=open(self.planner_log, "a"),
                                          stderr=subprocess.STDOUT, env=self.planner_env)
        t_w = time.perf_counter()
        while open(self.planner_log, errors="ignore").read().count("Planner Warmed and Ready") <= n_ready:
            if self.interface.poll() is not None or time.perf_counter() - t_w > max_wait:
                raise RuntimeError("planner did not warm up")
            time.sleep(1.0)

    def stop_planner(self):
        if self.interface is not None and self.interface.poll() is None:
            self.interface.terminate()
            try:
                self.interface.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.interface.kill()
        self.interface = None

    def kill_own_gazebo(self):
        for pid in gz_pids():
            subprocess.call(["kill", "-9", str(pid)])

    def spin_in_place(self, omega=0.4):  # same AMCL warm-up as upstream
        cmd = Twist()
        cmd.angular.z = omega
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) * omega < 2 * np.pi:
            self.pub_vel.publish(cmd)
            time.sleep(0.02)

    def publish_initial_pose(self, x, y):
        # AMCL integrates the first (invalid) odometry of the freshly spawned kobuki and its pose becomes NaN;
        # re-initializing it once odometry is valid fixes this (not needed in the authors' setup)
        p = PoseWithCovarianceStamped()
        p.header.frame_id = "map"
        p.header.stamp = rospy.Time.now()
        p.pose.pose.position.x, p.pose.pose.position.y = x, y
        p.pose.pose.orientation.w = 1.0
        p.pose.covariance[0] = p.pose.covariance[7] = 0.25
        p.pose.covariance[35] = 0.068
        self.pub_init.publish(p)

    def publish_goal(self, x, y):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.header.stamp = rospy.Time.now()
        p.pose.position.x, p.pose.position.y = x, y
        p.pose.orientation.w = 1.0
        self.pub_goal.publish(p)

    def run(self):
        a = self.args
        world = Worlds[a.world]
        wp = WORLD_params[world]
        scene = os.path.join(WS, "src", "pedsim_ros_with_gazebo", "pedsim_simulator", "scenarios", SCENES[(a.world, a.agents)])
        map_file = wp[Launch_Args.map_file]
        if not os.path.isfile(map_file):  # upstream typo: the Freiburg map folder is spelled "gazebo_frieburg"
            map_file = map_file.replace("gazebo_freiburg", "gazebo_frieburg")
        goals = list(csv.DictReader(open(wp[Launch_Args.goals_file])))[:a.runs]
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        done = set()
        if os.path.isfile(a.out):
            done = {int(r["run"]) for r in csv.DictReader(open(a.out))}
        else:
            with open(a.out, "w", newline="") as f:
                csv.DictWriter(f, FIELDS).writeheader()

        # the planner needs the conda env (torch, JAX); roslaunch itself and xacro need the system python
        ck = os.path.join(WS, "src", "crowd_fm", "flownav", "flownav", "checkpoints", "final")
        params = dict(vel_topic=self.vel_topic, flow_model_path=os.path.join(ck, "filtered_dynamic_7.ckpt"),
                      score_model_path=os.path.join(ck, "scoring_best.ckpt"), **CONFIGS[a.config])
        self.planner_cmd = ([a.planner_python, "-u", os.path.join(WS, "repro", "ros_interface_upstream.py"),
                             "__name:=ros_interface"] + [f"_{k}:={v}" for k, v in params.items()])
        self.planner_env = dict(os.environ, PATH=os.path.dirname(a.planner_python) + ":" + os.environ["PATH"])  # conda g++ for torch.compile
        self.planner_log = a.out.replace(".csv", "_planner.log")
        self.interface = None
        self.launch_log = open(a.out.replace(".csv", "_launch.log"), "a")
        tx, ty = wp[Launch_Args.translation]
        for i, g in enumerate(goals):
            if i in done:
                continue
            sx, sy, gx, gy = (float(g[k]) for k in ("start_x", "start_y", "goal_x", "goal_y"))
            self.start("pedsim", os.path.join(WS, "repro", "pedsim_nav_headless.launch"), {
                "gui": "false", "map_file": map_file, "world_name": wp[Launch_Args.world_name],
                "scene_file": scene, "pose_initial_x": sx + tx, "pose_initial_y": sy + ty,
                "initial_pose_x": sx, "initial_pose_y": sy, "initial_pose_a": 0.0})
            time.sleep(a.warmup)
            self.publish_initial_pose(sx, sy)
            time.sleep(2.0)
            self.spin_in_place()
            time.sleep(10)
            self.reset()
            self.active = True
            # a fresh planner per episode: rospy raises ROSTimeMovedBackwardsException when Gazebo restarts its clock
            self.start_planner()
            self.reset()
            for _ in range(3):  # latched-free topic: repeat so every subscriber gets it
                self.publish_goal(gx, gy)
                time.sleep(0.3)
            t0 = time.perf_counter()
            s0 = rospy.get_time()
            timeout = False
            while not (self.collision or self.reached_goal):
                if time.perf_counter() - t0 > a.timeout:
                    timeout = True
                    break
                time.sleep(0.1)
            dt = time.perf_counter() - t0  # wall clock, as upstream
            ds = rospy.get_time() - s0  # simulation time (Gazebo may run slower than real time)
            self.active = False
            P = np.asarray(self.pos) if self.pos else np.zeros((1, 2))
            row = dict(run=i, start_x=sx, start_y=sy, goal_x=gx, goal_y=gy,
                       reached_goal=bool(self.reached_goal and not self.collision), collision=self.collision,
                       timeout=timeout, average_velocity=round(float(np.mean(self.vel)) if self.vel else 0.0, 3),
                       path_length=round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 3),
                       trajectory_time=round(dt, 2), sim_time=round(ds, 2),
                       goal_dist_end=round(self.goal_dist, 3), min_ped_dist=round(self.min_ped, 3))
            with open(a.out, "a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerow(row)
            print(f"[{a.world}/{a.agents}/{a.config}] run {i}: {row}", flush=True)
            self.stop_planner()
            self.stop("pedsim")
            self.kill_own_gazebo()
            time.sleep(8.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world", choices=["freiburg", "cumberland"], default="freiburg")
    p.add_argument("--agents", type=int, choices=[25, 35], default=35)
    p.add_argument("--runs", type=int, default=15)
    p.add_argument("--config", choices=list(CONFIGS), default="full")
    p.add_argument("--timeout", type=float, default=150.0)
    p.add_argument("--warmup", type=float, default=8.0)
    p.add_argument("--out", default=None)
    p.add_argument("--planner-python", default="/root/miniconda3/envs/crowd_fm/bin/python")
    args = p.parse_args(rospy.myargv()[1:])
    args.out = args.out or os.path.join(WS, "repro", "results", f"{args.world}_{args.agents}_{args.config}.csv")
    rospy.init_node("repro_benchmark", log_level=rospy.ERROR, disable_signals=True)
    r = Repro(args)
    try:
        r.run()
    finally:
        if getattr(r, "interface", None) is not None and r.interface.poll() is None:
            r.interface.terminate()
        for name in list(r.processes):
            r.stop(name, wait=1.0)
        r.kill_own_gazebo()


if __name__ == "__main__":
    main()
