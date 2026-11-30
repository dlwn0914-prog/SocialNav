#!/usr/bin/env python
"""Synthetic pilot participants in the page's record format, to test
utils/analyze_pilot.py end to end before (and alongside) real answers.

theta_i = sqrt(w) * theta_common + sqrt(1 - w) * theta_individual (both N(0, I),
unit-normalized), w = --shared-weight: w = 0 makes everyone different (personal
should beat shared), w = 1 makes everyone alike (personal ~ shared). Each answer
P(A) = sigmoid(c (u_A - u_B)) over the pilot's normalized features, c =
--answer-scale. Answers follow the v3 page: the 10 train questions (shuffled)
first, then the 8 test and 2 repeat questions (sides swapped); screen side
random. --order-violations k makes the first k participants answer one test
question inside the train block (they must be excluded).

Usage:
    PYTHONPATH=. .venv/bin/python utils/simulate_pilot_answers.py --n 20 --out <dir>
"""
import argparse
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default="results/codebook/pilot_v3/questions.json")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--shared-weight", type=float, default=0.0)
    p.add_argument("--answer-scale", type=float, default=5.0)
    p.add_argument("--order-violations", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    Q = json.load(open(args.questions))
    qs = {q["id"]: q for q in Q["questions"]}
    D = len(Q["features"])
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    common = unit(rng.normal(size=D))
    os.makedirs(args.out, exist_ok=True)
    for i in range(args.n):
        theta = unit(np.sqrt(args.shared_weight) * common + np.sqrt(1 - args.shared_weight) * unit(rng.normal(size=D)))
        train = [q for q in qs if qs[q]["split"] == "train"]
        rest = [q for q in qs if qs[q]["split"] != "train"]
        rng.shuffle(train)
        rng.shuffle(rest)
        order = train + rest
        if i < args.order_violations:  # one test question answered inside the train block
            order.remove(rest[0])
            order.insert(3, rest[0])
        answers, picked_code = {}, {}
        for n, qid in enumerate(order):
            q = qs[qid]
            x = np.array(q["x"])
            p_a = 1 / (1 + np.exp(-args.answer_scale * (x[0] - x[1]) @ theta))
            picked = int(rng.random() >= p_a)  # 0 = option A
            answers[qid] = {"picked": picked, "n": n, "left": int(rng.integers(2)),
                            "ms": int(rng.lognormal(np.log(3000), 0.5)), "code": int(q["codes"][picked])}
            picked_code[qid] = picked
        doc = {"code": f"sim{i:02d}", "version": "sim", "answers": answers}
        json.dump(doc, open(os.path.join(args.out, f"sim{i:02d}.json"), "w"))
    print(f"{args.n} participants -> {args.out}")


if __name__ == "__main__":
    main()
