#!/usr/bin/env python
"""Codebooks without a VQ-VAE, for the codebook ablation: candidates from
  kmeans   k-means (K centroids, k-means++ init, 20 restarts) on the training
           split's deviations from constant velocity, the same input the VQ-VAE
           is trained on (heading frame, 6 points every 0.8 s)
  lattice  a hand-made motion-primitive set in the spirit of state lattices
           (Pivtoraiko et al. 2009): smooth lateral offsets at 4.8 s of
           {-2, -0.67, +0.67, +2} m times along-track offsets of
           {-2.4, -1.2, 0, +1.2} m (slow down ... speed up), K = 16
Saved as a checkpoint that load_codebook (src/preference/traj_vqvae.py) reads,
so utils/train_code_prior.py and utils/style_preference_benchmark.py take it
in place of a VQ-VAE checkpoint.

Usage:
    PYTHONPATH=. .venv/bin/python utils/fixed_codebook.py --kind kmeans \
        --data /home/nuri2/datasets/grandcentral/traj_codebook.npz --out results/codebook/review/gc_kmeans16.pt
"""
import argparse

import numpy as np
import torch
from sklearn.cluster import KMeans

from src.preference.traj_vqvae import deviation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["kmeans", "lattice"], default="kmeans")
    p.add_argument("--data", default="/home/nuri2/datasets/grandcentral/traj_codebook.npz")
    p.add_argument("--codes", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    d = np.load(args.data)
    H = d["future"].shape[1]
    tr = d["split"] == 0
    dev = deviation(torch.tensor(d["future"][tr]), torch.tensor(d["speed"][tr])).numpy()
    if args.kind == "kmeans":
        km = KMeans(args.codes, n_init=20, random_state=args.seed).fit(dev.reshape(len(dev), -1))
        cent = km.cluster_centers_.reshape(-1, H, 2)
    else:
        assert args.codes == 16, "the lattice has 4 x 4 primitives"
        s = np.arange(1, H + 1) / H  # 0..1 along the horizon
        lat = (3 * s ** 2 - 2 * s ** 3)  # smooth step: starts tangent to the current heading
        cent = np.array([np.stack([a * s, l * lat], axis=-1) for a in (-2.4, -1.2, 0.0, 1.2)
                         for l in (-2.0, -2 / 3, 2 / 3, 2.0)])
    rec = np.linalg.norm(dev[:, None] - cent[None], axis=-1).mean(-1).min(1)  # ADE to the nearest code
    print(f"{args.kind}: {len(cent)} codes, training ADE to nearest code {rec.mean():.3f} m "
          f"(median {np.median(rec):.3f}); max end lateral {np.abs(cent[:, -1, 1]).max():.2f} m")
    torch.save({"centroids": torch.tensor(cent, dtype=torch.float32),
                "args": {"codes": len(cent), "kind": args.kind, "data": args.data, "reference": "heading",
                         "seed": args.seed}}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
