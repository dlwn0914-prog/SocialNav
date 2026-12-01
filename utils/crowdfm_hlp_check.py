#!/usr/bin/env python
"""Offline check of a Crowd-FM claim on the reproduced candidates (Sec. 3 of the paper).

Crowd-FM (Singha et al., Fig. 6) reports that its learned scoring function lowers the human-likeness
metric HLP = mean_t ||P_c(t) - P_h(t)||, the distance between the executed path and the human's path,
but gives the values only as a bar chart. On the 900 Grand Central scenes whose candidates we generated
with the authors' code (crowd_fm_ws/scenarios_gcp/v3), P_h is what the pedestrian really did; we compare
the HLP of the scorer's choice with PRIEST's best candidate, a random candidate (mean over the 20) and the
closest candidate (lower bound). Times 0.8, 1.6, 2.4 s (the GC annotations are 0.8 s apart; the
candidates span 3.0 s and are interpolated). 95% bootstrap CIs over people (6 scenes each).

Usage:
    PYTHONPATH=. .venv/bin/python utils/crowdfm_hlp_check.py --out results/codebook/generator/crowdfm_hlp.json
"""
import argparse
import glob
import json
import os

import numpy as np

from utils.build_gc_scenes import FPS, read_track


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", default="/home/nuri2/crowd_fm_ws/scenarios_gcp/v3")
    p.add_argument("--annot-dir", default="/home/nuri2/datasets/grandcentral/raw/opentraj/datasets/GC/Annotation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    tracks = {}
    rows, people = [], []
    for path in sorted(glob.glob(os.path.join(args.scenes, "scenario_gcp_*.json"))):
        s = json.load(open(path))
        src = s["source"]
        pid, f0 = src["ego_ped_id"], src["frame"]
        if pid not in tracks:
            tracks[pid] = read_track(os.path.join(args.annot_dir, f"{pid:06d}.txt"))
        frames, w = tracks[pid]
        k0 = np.where(frames == f0)[0]
        if len(k0) == 0:
            continue
        k0 = int(k0[0])
        ks = [k0 + j for j in (1, 2, 3)]
        if ks[-1] >= len(frames) or any(frames[k] - frames[k0] != 20 * j for k, j in zip(ks, (1, 2, 3))):
            continue  # need consecutive annotations 0.8 / 1.6 / 2.4 s ahead
        # robot frame of the scene: origin at the pedestrian, x along their current velocity
        nb = k0 + 1 if k0 + 1 < len(frames) else k0 - 1
        v = (w[max(k0, nb)] - w[min(k0, nb)]) / (abs(frames[nb] - frames[k0]) / FPS)
        th = np.arctan2(v[1], v[0])
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        human = (w[ks] - w[k0]) @ R.T  # (3, 2)
        cand = np.asarray(s["candidates"], float)  # (20, 30, 2)
        tc = np.linspace(0.0, s["traj_duration"], cand.shape[1])
        t = np.array([0.8, 1.6, 2.4])
        ci = np.stack([np.stack([np.interp(t, tc, c[:, d]) for d in (0, 1)], -1) for c in cand])  # (20, 3, 2)
        hlp = np.linalg.norm(ci - human[None], axis=-1).mean(1)  # (20,)
        rows.append(dict(scorer=hlp[int(np.argmax(s["scorer_scores"]))], priest=hlp[int(s["priest_best_idx"])],
                         random=hlp.mean(), closest=hlp.min()))
        people.append(src["person"])
    people = np.array(people)
    keys = ["scorer", "priest", "random", "closest"]
    X = {k: np.array([r[k] for r in rows]) for k in keys}
    uniq = np.unique(people)
    idx = [np.where(people == u)[0] for u in uniq]

    def boot(x):
        b = [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))]) for _ in range(2000)]
        m = [x[j].mean() for j in b]
        return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    res = {"n_scenes": len(rows), "n_people": len(uniq), "hlp": {k: boot(X[k]) for k in keys},
           "scorer_minus": {k: boot(X["scorer"] - X[k]) for k in ("priest", "random")},
           "scorer_below_random_share": float(np.mean(X["scorer"] < X["random"]))}
    print(f"{res['n_scenes']} scenes from {res['n_people']} people; HLP [m] over 0.8-2.4 s (95% CI over people)")
    for k in keys:
        m, lo, hi = res["hlp"][k]
        print(f"  {k:8s} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    for k, (m, lo, hi) in res["scorer_minus"].items():
        print(f"  scorer - {k}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
