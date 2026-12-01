#!/usr/bin/env python
"""Re-analysis of utils/style_preference_benchmark.py runs saved with --dump.

For a pair of methods A - B at a query count, from the per-(user, test situation) losses:
  user boot    95% CI with users resampled (what the paper's tables use)
  two-way      95% CI with users AND test pedestrians resampled (situations of the same person are
               correlated, and on ETH/UCY 590 test situations come from 78 people)
  range>p10    normalized regret over the (user, situation) pairs whose utility range among the safe
               candidates is above the run's 10th percentile (small ranges make Eq. 4 noisy)
  raw          unnormalized regret u_max - u_pick (theta* has unit norm, features standardized)

Usage:
    PYTHONPATH=. .venv/bin/python utils/review_analysis.py results/codebook/review/main_eth_gauss.npz \
        --pairs EUBO-Random,EUBO-InfoGain --checkpoints 5,20
"""
import argparse
import json

import numpy as np


def two_way(D, pid_of, rng, n=2000):
    """D (U, T) per-(user, situation) values, pid_of (U, T) person ids -> (mean, lo, hi)."""
    U = D.shape[0]
    people, inv = np.unique(pid_of, return_inverse=True)
    inv = inv.reshape(pid_of.shape)
    means = np.empty(n)
    for b in range(n):
        cu = np.bincount(rng.integers(0, U, U), minlength=U)
        cp = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
        w = cu[:, None] * cp[inv]
        means[b] = (w * D).sum() / max(w.sum(), 1)
    return float(D.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def user_boot(D, rng, n=2000):
    x = D.mean(1)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def analyze(path, pairs, checkpoints, seed=0):
    z = np.load(path)
    pid_of = z["pid"][z["test"]]
    rng = np.random.default_rng(seed)
    out = {}
    for pair in pairs:
        a, b = pair.split("-", 1) if pair.count("-") == 1 else _split(pair, z.files)
        for q in checkpoints:
            ka, kb = f"{a}@{q}", f"{b}@{q}"
            if ka not in z.files or kb not in z.files:
                continue
            A, B = z[ka], z[kb]
            rng_ = A[..., 1]  # utility range of the (user, situation), the same for both methods
            ra, rb = A[..., 0] / np.maximum(rng_, 1e-9), B[..., 0] / np.maximum(rng_, 1e-9)
            D = ra - rb
            keep = rng_ > np.percentile(rng_, 10)
            Dk = np.where(keep, D, 0.0)
            filt = (Dk.sum(1) / np.maximum(keep.sum(1), 1))
            fb = filt[rng.integers(0, len(filt), (2000, len(filt)))].mean(1)
            out[f"{a} - {b} @{q}"] = {
                "user_boot": user_boot(D, rng), "two_way": two_way(D, pid_of, rng),
                "range_gt_p10": (float(filt.mean()), float(np.percentile(fb, 2.5)), float(np.percentile(fb, 97.5))),
                "raw": user_boot(A[..., 0] - B[..., 0], rng)}
    return out


def _split(pair, files):
    names = sorted({f.split("@")[0] for f in files if "@" in f}, key=len, reverse=True)
    for a in names:
        if pair.startswith(a + "-") and pair[len(a) + 1:] in names:
            return a, pair[len(a) + 1:]
    raise ValueError(pair)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dumps", nargs="+")
    p.add_argument("--pairs", default="EUBO-Random,EUBO-InfoGain")
    p.add_argument("--checkpoints", default="5,20")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    res = {}
    for path in args.dumps:
        res[path] = r = analyze(path, args.pairs.split(","), [int(c) for c in args.checkpoints.split(",")])
        print(f"== {path}")
        for k, v in r.items():
            print(f"  {k:>28}: " + "  ".join(f"{m} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for m, x in v.items()))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
