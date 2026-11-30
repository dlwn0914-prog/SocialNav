#!/usr/bin/env python
"""Analysis of the style-preference pilot (questions from
utils/build_pilot_questionnaire.py, answers from the pilot page).

Per participant, a linear Bradley-Terry theta over the normalized style
features (laplace_posterior, prior N(0, I)) is fit on the train questions
("fit" in v1/v2) and scored on the held-out test questions, which never
enter any fit:
  personal   -- the participant's own theta
  shared     -- one theta fit on every OTHER participant's train answers
  prior      -- pick the more human-like option (higher log-prior)
  majority   -- per question, the answer most of the OTHER participants gave
                (model-free population baseline; ties count 0.5)
From v3 on, the page shows the whole train block before any test question
and records each answer's position (n); a participant who answered a test
question before finishing the train block is reported (order_ok = False).
(The leave-one-question-out score over train + test of earlier versions is
gone: it fit on test answers.)
Also: repeat consistency (same code picked when the question comes back with
sides swapped -- the ceiling any model can reach), screen-left bias, per-axis
choice rates, pairwise answer agreement between participants and the cosine
similarity of their thetas. Means come with a 95% bootstrap over participants;
personal - shared / prior / majority are paired per participant, with a
two-sided sign-flip permutation p-value.
Exclusions (fixed before looking at the answers): fewer than --min-fit train
answers, or a test answer given before the end of the train block
(order_ok = False; --keep-order-violations to keep them).
--tex / --tex-ko write the paper table (English / Korean) from the summary.

Answers, either
  JSON: the responses collection as exported (a list of docs, a list of
        {"id", "data"} rows, or {uid: doc}); a doc is the page's record
        {code, answers: {qid: {picked, ...}}}, picked = index into q["codes"]
  dir:  one JSON doc per participant (results sent from pilot_offline.html)
  CSV:  columns participant, qid, picked

Usage:
    PYTHONPATH=. .venv/bin/python utils/analyze_pilot.py \
        --answers results/codebook/pilot_v3/responses \
        --out results/codebook/pilot_v3/analysis.json \
        --tex paper/tables/pilot.tex --tex-ko paper_ko/tables/pilot.tex
"""
import argparse
import csv
import json
import os

import numpy as np

from src.preference.bayesian_query import laplace_posterior


def load_docs(path):
    """Page records from a JSON export, a single doc or a directory of docs."""
    if os.path.isdir(path):
        return [d for f in sorted(os.listdir(path)) if f.endswith(".json")
                for d in load_docs(os.path.join(path, f))]
    raw = json.load(open(path))
    if isinstance(raw, dict):
        raw = [raw] if "answers" in raw else [dict(v, _id=k) for k, v in raw.items()]
    return [r.get("data", r) for r in raw]


def load_answers(path):
    """Returns {participant: {qid: picked}}."""
    if path.endswith(".csv"):
        out = {}
        for row in csv.DictReader(open(path)):
            out.setdefault(row["participant"], {})[row["qid"]] = int(row["picked"])
        return out
    out = {}
    for n, doc in enumerate(load_docs(path)):
        name = doc.get("code") or doc.get("_id") or f"p{n}"
        while name in out:  # same code typed from two accounts
            name += "+"
        out[name] = {qid: int(a["picked"]) for qid, a in (doc.get("answers") or {}).items()}
    return out


def diffs(qs, picks, x):
    """Rows winner - loser for the answered questions."""
    return np.array([x[q["id"]][picks[q["id"]]] - x[q["id"]][1 - picks[q["id"]]] for q in qs])


def accuracy(theta, qs, picks, x):
    if not qs:
        return np.nan
    return float(np.mean([(diffs([q], picks, x)[0] @ theta > 0) for q in qs]))


def boot(v, rng, n=2000):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return [np.nan] * 3
    m = v[rng.integers(len(v), size=(n, len(v)))].mean(1)
    return [float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def signflip_p(v, rng, n=20000):
    """Two-sided sign-flip permutation p-value for mean(v) = 0 (paired differences)."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0 or not np.any(v):
        return np.nan
    null = (v * rng.choice([-1.0, 1.0], size=(n, len(v)))).mean(1)
    return float((np.sum(np.abs(null) >= abs(v.mean()) - 1e-12) + 1) / (n + 1))


def majority_accuracy(k, people, qs):
    """Share of k's answers on qs that match the majority of the other participants (ties 0.5)."""
    acc = []
    for q in qs:
        others = [b[q["id"]] for j, b in people.items() if j != k and q["id"] in b]
        if not others:
            continue
        m = np.mean(others)
        acc.append(0.5 if m == 0.5 else float((m > 0.5) == bool(people[k][q["id"]])))
    return float(np.mean(acc)) if acc else np.nan


def order_flags(docs, Q, alias):
    """{participant: True if every train answer came before every test/repeat answer} (v3 pages record n)."""
    blk = {q["id"]: alias.get(q["split"], q["split"]) for q in Q["questions"]}
    out = {}
    for n_doc, doc in enumerate(docs):
        name = doc.get("code") or doc.get("_id") or f"p{n_doc}"
        pos = {qid: r["n"] for qid, r in (doc.get("answers") or {}).items() if "n" in r}
        if pos:
            tr = [v for k, v in pos.items() if blk.get(k) == "fit"]
            te = [v for k, v in pos.items() if blk.get(k) in ("test", "repeat")]
            out[name] = bool(not tr or not te or max(tr) < min(te))
    return out


TEX = {
    "en": dict(
        caption="Pilot study: share of each participant's held-out test answers predicted, mean over participants "
                "[95\\% bootstrap interval]; differences are paired per participant (sign-flip permutation $p$). "
                "{n} participants, {n_test} test questions each. Chance is 0.5; repeat consistency bounds what any model can reach.",
        head="Predictor & accuracy & personal $-$ predictor",
        rows=[("personal", "Personal $\\hat\\theta$ (own 10 train answers)"),
              ("shared", "Shared $\\hat\\theta$ (other participants' train answers)"),
              ("majority", "Majority answer of the other participants"),
              ("prior", "Human prior (more typical path)")],
        repeat="Repeat consistency (same path, sides swapped)"),
    "ko": dict(
        caption="파일럿 연구: 각 참가자의 held-out test 응답 중 맞힌 비율의 참가자 평균 [95\\% bootstrap 구간]; "
                "차이는 참가자별로 짝지어 계산 (sign-flip 순열 $p$). 참가자 {n}명, 각 {n_test}개 test 질문. "
                "우연 수준은 0.5이며, 반복 일관성은 어떤 모델이든 도달할 수 있는 상한이다.",
        head="예측 방법 & 정확도 & 개인 $-$ 예측 방법",
        rows=[("personal", "개인 $\\hat\\theta$ (자신의 train 응답 10개)"),
              ("shared", "공유 $\\hat\\theta$ (다른 참가자들의 train 응답)"),
              ("majority", "다른 참가자들의 다수 응답"),
              ("prior", "인간 사전분포 (더 전형적인 경로)")],
        repeat="반복 일관성 (좌우를 바꾼 같은 질문)"),
}


def write_tex(path, lang, summary, n, n_test):
    t = TEX[lang]
    neg = lambda txt: txt.replace("-", "$-$")  # noqa: E731
    ci = lambda v, fmt: "--" if v is None or np.isnan(v[0]) else \
        neg(f"{v[0]:{fmt}} \\scriptsize{{[{v[1]:{fmt.replace('3f', '2f')}}, {v[2]:{fmt.replace('3f', '2f')}}]}}")  # noqa: E731
    lines = ["% generated by utils/analyze_pilot.py -- do not edit by hand",
             "\\begin{table}[t]", "\\centering",
             f"\\caption{{{t['caption'].format(n=n, n_test=n_test)}}}", "\\label{tab:pilot}",
             "\\small", "\\begin{tabular}{lcc}", "\\toprule", t["head"] + " \\\\", "\\midrule"]
    for key, label in t["rows"]:
        diff = ""
        if key != "personal":
            pv = summary[f"p_personal-{key}"]
            diff = ci(summary[f"personal-{key}"], "+.3f") + ("" if np.isnan(pv) else " \\scriptsize{$p<0.001$}" if pv < 0.001 else f" \\scriptsize{{$p={pv:.3f}$}}")
        lines.append(f"{label} & {ci(summary[key], '.3f')} & {diff} \\\\")
    lines += ["\\midrule", f"{t['repeat']} & {ci(summary['repeat'], '.3f')} & \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "w").write("\n".join(lines))
    print(f"-> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default="results/codebook/pilot_v3/questions.json")
    p.add_argument("--answers", required=True)
    p.add_argument("--min-fit", type=int, default=8, help="drop participants with fewer train answers")
    p.add_argument("--prior-std", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep-order-violations", action="store_true")
    p.add_argument("--out", default="results/codebook/pilot_v3/analysis.json")
    p.add_argument("--tex", default=None, help="write the English paper table here")
    p.add_argument("--tex-ko", default=None, help="write the Korean paper table here")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    Q = json.load(open(args.questions))
    feats = Q["features"]
    D = len(feats)
    x = {q["id"]: np.array(q["x"]) for q in Q["questions"]}
    answers = load_answers(args.answers)
    alias = {"train": "fit"}
    split = lambda s, a: [q for q in Q["questions"] if alias.get(q["split"], q["split"]) == s and q["id"] in a]
    docs = [] if args.answers.endswith(".csv") else load_docs(args.answers)
    order_ok = order_flags(docs, Q, alias)
    people = {k: a for k, a in answers.items() if len(split("fit", a)) >= args.min_fit
              and (args.keep_order_violations or order_ok.get(k, True))}
    print(f"{len(answers)} participants, {len(people)} kept (>= {args.min_fit} train answers"
          f"{'' if args.keep_order_violations else ', train block answered first'})")
    for k in sorted(set(answers) - set(people)):
        why = "order" if len(split("fit", answers[k])) >= args.min_fit else "too few train answers"
        print(f"  dropped {k}: {len(answers[k])} answers ({why})")

    thetas, rows = {}, {}
    for k, a in people.items():
        thetas[k], _ = laplace_posterior(diffs(split("fit", a), a, x), D, args.prior_std)
    for k, a in people.items():
        fit, test = split("fit", a), split("test", a)
        others = [diffs(split("fit", b), b, x) for j, b in people.items() if j != k]
        shared = laplace_posterior(np.concatenate(others), D, args.prior_std)[0] if others else np.zeros(D)
        human = np.eye(D)[feats.index("human")]
        rep = [a[q["id"]] == 1 - a[q["repeat_of"]]  # sides swapped: same code = other index
               for q in split("repeat", a) if q["repeat_of"] in a]
        rows[k] = {
            "n": len(a), "n_fit": len(fit), "n_test": len(test),
            "personal": accuracy(thetas[k], test, a, x),
            "shared": accuracy(shared, test, a, x),
            "prior": accuracy(human, test, a, x),
            "majority": majority_accuracy(k, people, test),
            "order_ok": order_ok.get(k),
            "repeat": float(np.mean(rep)) if rep else np.nan,
            "theta": thetas[k].round(3).tolist(),
            # per axis: rate of picking the option that is higher on that axis
            "axis_rate": {f: float(np.mean([x[q["id"]][a[q["id"]], i] > x[q["id"]][1 - a[q["id"]], i]
                                            for q in fit + test if q["axis"] == f]))
                          for i, f in enumerate(feats)},
        }

    # screen side bias and answer times need the page records (CSV has neither)
    kept = [d for n_doc, d in enumerate(docs) if (d.get("code") or d.get("_id") or f"p{n_doc}") in rows]
    left = [a["picked"] == a["left"] for d in kept for a in (d.get("answers") or {}).values() if "left" in a]
    ms = [a["ms"] for d in kept for a in (d.get("answers") or {}).values() if "ms" in a]

    names = sorted(rows)
    qids = [q["id"] for q in Q["questions"] if q["split"] != "repeat"]
    agree = [np.mean([people[i][q] == people[j][q] for q in qids if q in people[i] and q in people[j]])
             for n, i in enumerate(names) for j in names[n + 1:]]
    unit = {k: t / (np.linalg.norm(t) + 1e-12) for k, t in thetas.items()}
    cos = [float(unit[i] @ unit[j]) for n, i in enumerate(names) for j in names[n + 1:]]

    summary = {m: boot([rows[k][m] for k in names], rng) for m in ("personal", "shared", "majority", "prior", "repeat")}
    for m in ("shared", "majority", "prior"):
        d = [rows[k]["personal"] - rows[k][m] for k in names]
        summary[f"personal-{m}"] = boot(d, rng)
        summary[f"p_personal-{m}"] = signflip_p(d, rng)
    summary["n"] = len(names)
    summary["pair_agreement"] = [float(np.mean(agree)), float(np.min(agree)), float(np.max(agree))] if agree else None
    summary["theta_cos"] = [float(np.mean(cos)), float(np.min(cos)), float(np.max(cos))] if cos else None
    summary["left_rate"] = float(np.mean(left)) if left else None
    summary["median_ms"] = float(np.median(ms)) if ms else None

    print(f"\n{'participant':12s} {'n':>3s} {'pers':>5s} {'shared':>6s} {'major':>5s} {'prior':>5s} {'rep':>4s} {'order':>5s}  theta " + " ".join(feats))
    for k in names:
        r = rows[k]
        print(f"{k:12s} {r['n']:3d} {r['personal']:5.2f} {r['shared']:6.2f} {r['majority']:5.2f} {r['prior']:5.2f} "
              f"{r['repeat']:4.2f} {str(r.get('order_ok', '-')):>5s}  " + " ".join(f"{t:+.2f}" for t in r["theta"]))
    print("\nmean [95% CI over participants]")
    for m in ("personal", "shared", "majority", "prior", "repeat",
              "personal-shared", "personal-majority", "personal-prior"):
        v = summary[m]
        pv = f"  p = {summary['p_' + m]:.3f}" if "p_" + m in summary else ""
        print(f"  {m:18s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]{pv}")
    if agree:
        print(f"  answer agreement between participants  mean {summary['pair_agreement'][0]:.3f} "
              f"(min {summary['pair_agreement'][1]:.3f}, max {summary['pair_agreement'][2]:.3f})")
        print(f"  theta cosine between participants      mean {summary['theta_cos'][0]:+.3f} "
              f"(min {summary['theta_cos'][1]:+.3f}, max {summary['theta_cos'][2]:+.3f})")
    print("  per-axis rate of picking the higher option: " + ", ".join(
        f"{f} {np.mean([rows[k]['axis_rate'][f] for k in names]):.2f}" for f in feats))
    if left:
        print(f"  screen-left picks {summary['left_rate']:.3f}, median answer time {summary['median_ms'] / 1000:.1f} s")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"args": vars(args), "features": feats, "summary": summary, "participants": rows},
              open(args.out, "w"), indent=1)
    print(f"-> {args.out}")
    n_test = int(np.median([rows[k]["n_test"] for k in names])) if names else 0
    if args.tex:
        write_tex(args.tex, "en", summary, len(names), n_test)
    if args.tex_ko:
        write_tex(args.tex_ko, "ko", summary, len(names), n_test)


if __name__ == "__main__":
    main()
