"""Standalone (no-ROS) script: run Crowd-FM's actual flow model + PRIEST
refinement on a synthetic-but-realistic crowd scenario, and dump the K
resulting refined trajectory candidates (as (x,y) waypoints) plus the
scene (static obstacles, dynamic pedestrians, goal) to JSON, so the real
candidates can be fed into SocialNav's active_query.py machinery on the
host, instead of preference_poc.py's made-up synthetic candidates.

Mirrors exactly what src/ros_interface.py's plan() does at inference time:
  generate_trajectories_for_timestep (flow model, K candidates)
  -> TrajectorySelector.scorer (human-likeness score per candidate)
  -> PriestPlanner.run_optimization (refines ALL K candidates for collision/smoothness)
  -> coeffs -> waypoints via Bernstein basis P_np
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/crowd_fm_ws/src/crowd_fm")
sys.path.insert(0, "/root/crowd_fm_ws/src/crowd_fm/flownav")

from flownav.helpers.bernstein import bernstein
from flownav.helpers.inference_functions import generate_trajectories_for_timestep
from flownav.models.flow import Flow
from flownav.models.scoring_function import TrajectorySelector
from flownav.navigation.priest import PriestPlanner

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "/root/crowd_fm_ws/src/crowd_fm/flownav/flownav/checkpoints/final"
FLOW_CKPT = f"{CKPT_DIR}/filtered_dynamic_7.ckpt"
SCORE_CKPT = f"{CKPT_DIR}/scoring_best.ckpt"

NUM_TRAJECTORIES = 20
NUM_DYNAMIC_OBSTACLES = 10
MAX_SCAN_POINTS = 500
COST_WEIGHTS = {"goal": 1.0, "smoothness": 0.5, "collision": 8.0}


def build_crowd_scene(rng, num_people, x_range, y_range):
    """A corridor with a wall on each side and a small group of people
    genuinely in the robot's way between it and the goal (same spirit as
    crowd_citywalker_integration_demo.py's synthetic_crowd, but built
    directly in Crowd-FM's own obstacle representation).

    num_people / x_range / y_range: let the caller sweep crowd density and
    layout (sparse/spread/clustered/dense/off-to-one-side) across several
    scenarios -- see crowd_fm_ws/run_scenarios.sh."""
    goal = np.array([8.0, 0.0], dtype=np.float32)

    wall_y = np.linspace(-3.0, 3.0, 60)
    left_wall = np.stack([np.full_like(wall_y, 9.0), wall_y], axis=1)
    wall_x = np.linspace(0.5, 8.5, 60)
    top_wall = np.stack([wall_x, np.full_like(wall_x, 2.5)], axis=1)
    bot_wall = np.stack([wall_x, np.full_like(wall_x, -2.5)], axis=1)
    static_pts = np.concatenate([left_wall, top_wall, bot_wall], axis=0).astype(np.float32)

    # NOTE: this PRIEST config's refined candidates all converge to a fixed
    # ~3.0m horizon (tracking_weight pulls every candidate to the same
    # endpoint over a fixed time_horizon) -- verified empirically after a
    # first run placed people at x=4-5.5 and got zero variance in both
    # target_alignment_cos and min_dist_to_agents (people entirely
    # out of every candidate's reach). x_range must stay within that reach,
    # same lesson as candidate_reach_scale() in
    # utils/crowd_citywalker_integration_demo.py.
    px = rng.uniform(x_range[0], x_range[1], size=num_people)
    py = rng.uniform(y_range[0], y_range[1], size=num_people)
    pvx = rng.uniform(-0.3, 0.3, size=num_people)
    pvy = rng.uniform(-0.3, 0.3, size=num_people)
    ids = np.arange(num_people)
    people = np.stack([ids, px, py, pvx, pvy], axis=1).astype(np.float32)

    pad_n = NUM_DYNAMIC_OBSTACLES - num_people
    pad_ids = np.arange(num_people, num_people + pad_n)
    pad = np.stack(
        [pad_ids, np.full(pad_n, 1000.0), np.full(pad_n, 1000.0), np.zeros(pad_n), np.zeros(pad_n)], axis=1
    ).astype(np.float32)
    dyn_obs = np.concatenate([people, pad], axis=0)

    return static_pts, dyn_obs, goal, people[:, 1:3]


def load_scene_json(path):
    """Scene from a file instead of build_crowd_scene's random placement --
    e.g. real pedestrian layouts from SocialNav/utils/build_gc_scenes.py
    (Grand Central). File: goal [x, y], people [[x, y, vx, vy], ...] in the
    robot frame, static_obstacles [[x, y], ...]. Same return contract as
    build_crowd_scene."""
    d = json.load(open(path))
    goal = np.array(d["goal"], dtype=np.float32)
    static_pts = np.array(d["static_obstacles"], dtype=np.float32)
    people_rows = np.array(d["people"], dtype=np.float32).reshape(-1, 4)
    n = len(people_rows)
    people = np.concatenate([np.arange(n, dtype=np.float32)[:, None], people_rows], axis=1)
    pad_n = NUM_DYNAMIC_OBSTACLES - n
    pad = np.stack(
        [np.arange(n, n + pad_n), np.full(pad_n, 1000.0), np.full(pad_n, 1000.0), np.zeros(pad_n), np.zeros(pad_n)], axis=1
    ).astype(np.float32)
    return static_pts, np.concatenate([people, pad], axis=0), goal, people[:, 1:3], d.get("source")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-people", type=int, default=4)
    p.add_argument("--x-min", type=float, default=1.0)
    p.add_argument("--x-max", type=float, default=2.6)
    p.add_argument("--y-min", type=float, default=-0.9)
    p.add_argument("--y-max", type=float, default=0.9)
    p.add_argument("--output", default="/root/crowd_fm_ws/real_candidates.json")
    p.add_argument("--scene-json", default=None, help="load the scene from a file (overrides --num-people/--x-*/--y-*)")
    # generation settings, defaults = the values every earlier scenario used
    p.add_argument("--num-trajectories", type=int, default=NUM_TRAJECTORIES)
    p.add_argument("--guidance-scale", type=float, default=0.01)
    p.add_argument("--tracking-weight", type=float, default=0.1, help="PRIEST pull toward the goal-direction endpoint")
    p.add_argument("--per-candidate-endpoint", action="store_true",
                   help="PRIEST keeps each flow sample's own endpoint instead of one shared terminal point")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    source = None
    if args.scene_json:
        static_pts_np, dyn_obs_np, goal_np, people_np, source = load_scene_json(args.scene_json)
    else:
        static_pts_np, dyn_obs_np, goal_np, people_np = build_crowd_scene(
            rng, args.num_people, (args.x_min, args.x_max), (args.y_min, args.y_max)
        )

    if static_pts_np.shape[0] < MAX_SCAN_POINTS:
        reps = int(np.ceil(MAX_SCAN_POINTS / static_pts_np.shape[0]))
        static_pts_np = np.tile(static_pts_np, (reps, 1))[:MAX_SCAN_POINTS]
    else:
        static_pts_np = static_pts_np[:MAX_SCAN_POINTS]

    static_obs = torch.from_numpy(static_pts_np).unsqueeze(0).to(DEVICE)
    dynamic_obs = torch.from_numpy(dyn_obs_np).unsqueeze(0).to(DEVICE)
    goal_pos = torch.from_numpy(goal_np).to(DEVICE)
    heading_to_goal = torch.atan2(goal_pos[1], goal_pos[0]).reshape(1, 1, 1).to(DEVICE)

    print("loading flow model...")
    flow_model = Flow.load_from_checkpoint(FLOW_CKPT, map_location=DEVICE).to(DEVICE)
    flow_model.eval()
    flow_model.freeze()

    print("loading scorer...")
    selector = TrajectorySelector.load_from_checkpoint(
        SCORE_CKPT, flow_model_path=FLOW_CKPT, strict=False, map_location=DEVICE
    ).to(DEVICE)
    selector.eval()

    print("generating flow candidates...")
    all_predicted_coeffs = generate_trajectories_for_timestep(
        flow_model,
        static_obs,
        heading_to_goal,
        static_obs,
        dynamic_obs,
        goal_pos,
        DEVICE,
        args.num_trajectories,
        use_guidance=True,
        guidance_scale=args.guidance_scale,
        cost_weights=COST_WEIGHTS,
    )

    with torch.no_grad():
        _, scores = selector(
            static_obs=static_obs,
            dynamic_obs=dynamic_obs,
            heading_to_goal=heading_to_goal.squeeze(0),
            goal_pos=goal_pos,
            candidates=all_predicted_coeffs.unsqueeze(0),
        )
    scores_np = scores.squeeze(0).detach().cpu().numpy()
    print(f"scorer scores (pretrained human-likeness): {scores_np}")

    print("running PRIEST refinement on all candidates...")
    priest_planner = PriestPlanner(
        num_dynamic_obstacles=NUM_DYNAMIC_OBSTACLES,
        num_static_obstacles=MAX_SCAN_POINTS,
        time_horizon=flow_model.traj_duration,
        trajectory_length=flow_model.bernstein_samples,
        tracking_weight=args.tracking_weight,
        per_candidate_endpoint=args.per_candidate_endpoint,
        smoothness_weight=1.2,
        static_obstacle_semi_minor_axis=0.5,
        static_obstacle_semi_major_axis=0.5,
        dynamic_obstacle_semi_minor_axis=0.68,
        dynamic_obstacle_semi_major_axis=0.68,
        num_waypoints=50,
        trajectory_batch_size=args.num_trajectories,
        max_outer_iterations=1,
        max_inner_iterations=13,
        max_velocity=1.2,
        desired_velocity=1.0,
    )

    valid_dyn = dyn_obs_np[np.linalg.norm(dyn_obs_np[:, 3:5], axis=1) >= 0]
    valid_dyn = dyn_obs_np[dyn_obs_np[:, 1] < 999.0]

    _, _, _, _, c_x_elite, c_y_elite, _, _, priest_idx, _ = priest_planner.run_optimization(
        initial_x_position=0.0,
        initial_y_position=0.0,
        initial_x_velocity=0.0,
        initial_y_velocity=0.0,
        initial_x_acceleration=0.0,
        initial_y_acceleration=0.0,
        goal_x_position=goal_np[0],
        goal_y_position=goal_np[1],
        dynamic_obstacle_x_positions=valid_dyn[:, 1] if valid_dyn.size > 0 else None,
        dynamic_obstacle_y_positions=valid_dyn[:, 2] if valid_dyn.size > 0 else None,
        dynamic_obstacle_x_velocities=valid_dyn[:, 3] if valid_dyn.size > 0 else None,
        dynamic_obstacle_y_velocities=valid_dyn[:, 4] if valid_dyn.size > 0 else None,
        static_obstacle_x_positions=static_pts_np[:, 0],
        static_obstacle_y_positions=static_pts_np[:, 1],
        custom_x_coefficients=all_predicted_coeffs[:, 0, :].detach().cpu().numpy(),
        custom_y_coefficients=all_predicted_coeffs[:, 1, :].detach().cpu().numpy(),
    )

    P_torch, _, _ = bernstein(flow_model.traj_duration, flow_model.bernstein_samples, device="cpu")
    P_np = P_torch.numpy()

    c_x_elite = np.array(c_x_elite)
    c_y_elite = np.array(c_y_elite)
    K = c_x_elite.shape[0]
    candidates_waypoints = []
    for k in range(K):
        wx = P_np @ c_x_elite[k]
        wy = P_np @ c_y_elite[k]
        candidates_waypoints.append(np.stack([wx, wy], axis=1).tolist())

    # pre-PRIEST flow samples, same Bernstein basis as the refined ones -- to tell
    # generator diversity apart from what refinement does to it
    raw_coeffs = all_predicted_coeffs.detach().cpu().numpy()
    raw_waypoints = [np.stack([P_np @ raw_coeffs[k, 0], P_np @ raw_coeffs[k, 1]], axis=1).tolist() for k in range(raw_coeffs.shape[0])]

    out = {
        "goal": goal_np.tolist(),
        "robot_start": [0.0, 0.0],
        "people": people_np.tolist(),
        "static_obstacles": static_pts_np.tolist(),
        "scorer_scores": scores_np.tolist(),
        "priest_best_idx": int(priest_idx),
        "candidates": candidates_waypoints,
        "raw_candidates": raw_waypoints,
        "people_vel": dyn_obs_np[dyn_obs_np[:, 1] < 999.0][:, 3:5].tolist(),
        "traj_duration": float(flow_model.traj_duration),
        "settings": {"num_trajectories": args.num_trajectories, "guidance_scale": args.guidance_scale,
                     "tracking_weight": args.tracking_weight,
                     "per_candidate_endpoint": args.per_candidate_endpoint},
    }
    if source is not None:
        out["source"] = source
    out_path = args.output
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"saved {K} real refined candidates to {out_path}")


if __name__ == "__main__":
    main()
