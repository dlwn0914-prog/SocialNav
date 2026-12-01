#!/usr/bin/env python3
"""Summarize the Crowd-FM reproduction runs against the paper (Singha et al., ICRA 2026).

Success = goal reached without a bumper contact within the timeout. Length, time and velocity are means over
successful runs (the paper does not say over which runs it averages; this is the usual convention). Time is
reported both in wall-clock seconds (what the upstream harness measures) and in simulation seconds.
95% Wilson intervals for success rates.

Usage: python3 repro/analyze.py [--json repro/results/summary.json]
"""
import argparse
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# Table I/II (35 agents) and Table V (score vs cost function) of the paper
PAPER = {
    ("freiburg", "full"): dict(runs=15, success=0.80, length=14.12, time=28.7, velocity=0.66),
    ("cumberland", "full"): dict(runs=15, success=0.87, length=16.18, time=36.49, velocity=0.71),
    ("freiburg", "cost"): dict(success=0.80),
    ("cumberland", "cost"): dict(success=0.80),
}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    n = len(rows)
    ok = [r for r in rows if r["reached_goal"] == "True"]
    k = len(ok)
    lo, hi = wilson(k, n)
    f = lambda key, rs: mean([float(r[key]) for r in rs])  # noqa: E731
    return dict(
        n=n, success=k / n if n else float("nan"), success_ci=[lo, hi],
        collision=sum(r["collision"] == "True" for r in rows) / n if n else float("nan"),
        timeout=sum(r["timeout"] == "True" for r in rows) / n if n else float("nan"),
        length=f("path_length", ok), time_wall=f("trajectory_time", ok), time_sim=f("sim_time", ok),
        velocity_odom=f("average_velocity", ok),
        velocity_len_over_sim=mean([float(r["path_length"]) / float(r["sim_time"]) for r in ok if float(r["sim_time"]) > 0]),
        min_ped_dist=mean([float(r["min_ped_dist"]) for r in rows if r["min_ped_dist"] not in ("inf", "nan")]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", default=os.path.join(HERE, "results", "summary.json"))
    args = p.parse_args()
    out = {}
    for world in ("freiburg", "cumberland"):
        for cfg in ("full", "cost", "vanilla"):
            path = os.path.join(HERE, "results", f"{world}_35_{cfg}.csv")
            if not os.path.isfile(path):
                continue
            s = summarize(path)
            out[f"{world}/{cfg}"] = dict(ours=s, paper=PAPER.get((world, cfg), {}))
            pp = PAPER.get((world, cfg), {})
            print(f"{world:10s} {cfg:5s} n={s['n']:2d}  success {s['success']:.2f} [{s['success_ci'][0]:.2f},{s['success_ci'][1]:.2f}]"
                  f" (paper {pp.get('success', float('nan')):.2f})  coll {s['collision']:.2f}  timeout {s['timeout']:.2f}"
                  f"  len {s['length']:.2f} (paper {pp.get('length', float('nan')):.2f})"
                  f"  time wall {s['time_wall']:.1f} / sim {s['time_sim']:.1f} (paper {pp.get('time', float('nan')):.1f})"
                  f"  vel odom {s['velocity_odom']:.2f} / len/sim {s['velocity_len_over_sim']:.2f} (paper {pp.get('velocity', float('nan')):.2f})"
                  f"  min ped {s['min_ped_dist']:.2f}")
    json.dump(out, open(args.json, "w"), indent=1)
    print(f"saved {args.json}")


if __name__ == "__main__":
    main()
