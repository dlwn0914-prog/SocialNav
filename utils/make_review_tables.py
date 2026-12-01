#!/usr/bin/env python
"""Appendix tables for the review experiments (results/codebook/review/):
  tables/shared.tex   users with a shared component (theta* ~ N(m e_human, I), normalized) and the
                      shared-preference baselines, next to the symmetric users of the main tables
  tables/review.tex   KG vs EUBO / InfoGain, two-way bootstrap, codebook ablation (k-means, lattice, K)

Usage:
    PYTHONPATH=. .venv/bin/python utils/make_review_tables.py --out-dir paper/tables --lang en
    PYTHONPATH=. .venv/bin/python utils/make_review_tables.py --out-dir paper_ko/tables --lang ko
"""
import argparse
import json
import os

import numpy as np

from utils.review_analysis import analyze

R = "results/codebook/review"
SHARED_ROW = "shared theta (other users' answers)"
DS = [("gc", "GC"), ("eth", "ETH/UCY")]

TXT = {
    "en": {
        "shared_cap": "Users with a shared component. Dense users as in Table~\\ref{tab:regret} (symmetric, population mean 0) and users "
                      "$\\theta^\\ast \\propto \\mathcal{N}(m\\,e_{\\text{human}}, I)$ with $m=1$ ($m=2$), of whom 84\\% (98\\%) prefer the more "
                      "human-like path. Shared $\\hat\\theta$: Bradley--Terry fit on the other 199 users' answers (one random question in each of "
                      "their 10 query situations), the same for every user. EUBO-shared: EUBO with the shared $\\hat\\theta$ as prior mean. "
                      "Simple regret on held-out situations; paired differences with 95\\% bootstrap CI over users; $^\\dagger$: CI excludes 0.",
        "users": "Users", "sym": "symmetric", "row_prior": "human prior", "row_pop": "population mean $\\theta^\\ast$ (oracle)",
        "row_shared": "shared $\\hat\\theta$ (other users)", "row_eubo": "EUBO, 5 q", "row_eubos": "EUBO-shared, 5 q",
        "row_d1": "EUBO-shared, 5 q $-$ shared $\\hat\\theta$", "row_d2": "EUBO-shared $-$ EUBO, 5 q",
        "review_cap": "Query rules, bootstrap and codebooks. (a) Knowledge-gradient queries (KG) against EUBO and InfoGain, paired regret differences "
                      "with 95\\% bootstrap CI over users. (b) EUBO $-$ Random at five queries with users only resampled and with users and "
                      "test pedestrians resampled (two-way). (c) Codebooks on the same pipeline (k-means: on the training deviations; lattice: smooth lateral offsets of $\\pm$0.67 and $\\pm$2\\,m times along-track offsets of $-$2.4, $-$1.2, 0 and +1.2\\,m at 4.8\\,s): ADE of the nearest code to held-out paths "
                      "(coverage), ADE of the prior's top code, safe candidates per situation, and simple regret (dense users) within each "
                      "codebook's own safe set, which is not comparable across codebooks.",
        "kg": "(a) Query rule", "boot": "(b) Bootstrap", "cb": "(c) Codebook",
        "cb_cols": "codebook & coverage ADE & prior ADE & safe & prior & Random 5 q & EUBO 5 q",
        "user_boot": "users", "two_way": "two-way",
    },
    "ko": {
        "shared_cap": "공통 성분이 있는 사용자. 밀집 사용자는 Table~\\ref{tab:regret}과 같고(대칭, 모집단 평균 0), "
                      "$\\theta^\\ast \\propto \\mathcal{N}(m\\,e_{\\text{human}}, I)$ 사용자는 $m=1$($m=2$)일 때 84\\%(98\\%)가 더 사람 같은 "
                      "경로를 선호한다. 공유 $\\hat\\theta$: 다른 사용자 199명의 답변(각자의 질문 상황 10개마다 무작위 질문 하나)에 적합한 "
                      "Bradley--Terry, 모든 사용자에게 동일. EUBO-공유: 공유 $\\hat\\theta$를 사전분포 평균으로 쓰는 EUBO. 학습에 쓰지 않은 "
                      "상황에서의 단순 regret, 쌍대 차이와 사용자에 대한 95\\% 부트스트랩 CI; $^\\dagger$: CI가 0을 포함하지 않음.",
        "users": "사용자", "sym": "대칭", "row_prior": "인간 사전분포", "row_pop": "모집단 평균 $\\theta^\\ast$ (오라클)",
        "row_shared": "공유 $\\hat\\theta$ (다른 사용자)", "row_eubo": "EUBO, 5 q", "row_eubos": "EUBO-공유, 5 q",
        "row_d1": "EUBO-공유, 5 q $-$ 공유 $\\hat\\theta$", "row_d2": "EUBO-공유 $-$ EUBO, 5 q",
        "review_cap": "질문 규칙, 부트스트랩, 코드북. (a) 지식 기울기 질문(KG)과 EUBO, InfoGain의 쌍대 regret 차이, 사용자에 대한 95\\% 부트스트랩 CI. "
                      "(b) 다섯 질문에서의 EUBO $-$ Random, 사용자만 재표집한 경우와 사용자와 테스트 보행자를 함께 재표집한 경우(이원). "
                      "(c) 같은 파이프라인에서의 코드북(k-means: 학습 편차에 대해; 격자: 4.8\\,s에서 매끄러운 측방 오프셋 $\\pm$0.67, $\\pm$2\\,m와 진행 방향 오프셋 $-$2.4, $-$1.2, 0, +1.2\\,m의 조합): 학습에 쓰지 않은 경로에 대한 가장 가까운 코드의 ADE(커버리지), 사전분포 최상위 "
                      "코드의 ADE, 상황당 안전 후보 수, 각 코드북 자신의 안전 집합 안에서의 단순 regret(밀집 사용자; 코드북 간 비교 불가).",
        "kg": "(a) 질문 규칙", "boot": "(b) 부트스트랩", "cb": "(c) 코드북",
        "cb_cols": "코드북 & 커버리지 ADE & 사전분포 ADE & 안전 & 사전분포 & Random 5 q & EUBO 5 q",
        "user_boot": "사용자", "two_way": "이원",
    },
}


def fmt_ci(x, dag=True):
    m, lo, hi = x
    d = "$^\\dagger$" if dag and (lo > 0 or hi < 0) else ""
    s = lambda v: f"{v:+.3f}".replace("-", "$-$")  # noqa: E731
    return f"{s(m)}{d} \\scriptsize{{[{s(lo)}, {s(hi)}]}}"


def reg(d, row):
    return d["rows"][row]["regret"][0]


def curve(d, m, q):
    return d["curves"][m][str(q)]["regret"][0]


def shared_table(t):
    cols = []
    for ds, name in DS:
        for tag, lab in [(f"main_{ds}_gauss", t["sym"]), (f"shift1_{ds}", "$m=1$"), (f"shift2_{ds}", "$m=2$")]:
            cols.append((f"{R}/{tag}", f"{name}, {lab}"))
    J = {p: json.load(open(p + ".json")) for p, _ in cols}
    A = {p: analyze(p + ".npz", ["EUBO-shared-Shared", "EUBO-shared-EUBO"], [0, 5]) for p, _ in cols}
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{t['shared_cap']}}}", "\\label{tab:shared}",
             "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(cols) + "}",
             "\\toprule", " & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule"]
    rows = [(t["row_prior"], lambda p: f"{reg(J[p], 'human prior (argmax log p)'):.3f}"),
            (t["row_pop"], lambda p: f"{reg(J[p], 'population mean theta*'):.3f}"),
            (t["row_shared"], lambda p: f"{reg(J[p], SHARED_ROW):.3f}"),
            (t["row_eubo"], lambda p: f"{curve(J[p], 'EUBO', 5):.3f}"),
            (t["row_eubos"], lambda p: f"{curve(J[p], 'EUBO-shared', 5):.3f}")]
    for lab, f in rows:
        lines.append(lab + " & " + " & ".join(f(p) for p, _ in cols) + " \\\\")
    lines.append("\\midrule")
    # EUBO-shared after 5 q against the shared theta alone (0 q of EUBO-shared is the shared theta)
    d1 = lambda p: fmt_ci(_pair(p + ".npz", "EUBO-shared", 5, "Shared", 0))  # noqa: E731
    lines.append(t["row_d1"] + " & " + " & ".join(d1(p) for p, _ in cols) + " \\\\")
    lines.append(t["row_d2"] + " & " + " & ".join(fmt_ci(A[p]["EUBO-shared - EUBO @5"]["user_boot"]) for p, _ in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def _pair(path, a, qa, b, qb, seed=0):
    z = np.load(path)
    A, B = z[f"{a}@{qa}"], z[f"{b}@{qb}"]
    r = np.maximum(A[..., 1], 1e-9)
    x = (A[..., 0] / r - B[..., 0] / r).mean(1)
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def review_table(t):
    sets = [(f"{ds}_{u}", f"{name} {'dense' if u == 'gauss' else 'sparse'}") for ds, name in DS for u in ("gauss", "sparse")]
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{t['review_cap']}}}", "\\label{tab:review}",
             "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(sets) + "}",
             "\\toprule", f"{t['kg']} & " + " & ".join(n for _, n in sets) + " \\\\", "\\midrule"]
    K = {s: analyze(f"{R}/kg_{s}.npz", ["KG-EUBO", "KG-InfoGain"], [5, 20]) for s, _ in sets}
    for pair in ["KG - EUBO", "KG - InfoGain"]:
        for q in (5, 20):
            lines.append(f"{pair.replace('-', '$-$')}, {q} q & " + " & ".join(fmt_ci(K[s][f"{pair} @{q}"]["user_boot"]) for s, _ in sets) + " \\\\")
    lines += ["\\midrule", f"{t['boot']} & " + " & ".join(n for _, n in sets) + " \\\\", "\\midrule"]
    B = {s: analyze(f"{R}/main_{s}.npz", ["EUBO-Random"], [5]) for s, _ in sets}
    for k in ("user_boot", "two_way"):
        lines.append(f"EUBO $-$ Random, 5 q, {t[k]} & " + " & ".join(fmt_ci(B[s]["EUBO - Random @5"][k]) for s, _ in sets) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\vspace{4pt}", "", "\\setlength{\\tabcolsep}{4pt}",
              "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lcccccc}", "\\toprule", f"\\multicolumn{{7}}{{l}}{{{t['cb']}}} \\\\", t["cb_cols"] + " \\\\", "\\midrule"]
    cbs = [("GC", "VQ-VAE, $K=16$", "results/codebook/goalfix/gc_dest_s1.json", f"{R}/main_gc_gauss.json"),
           ("GC", "VQ-VAE, $K=8$", f"{R}/gc_vq8_dest_s1.json", f"{R}/cb_gc_vq8_gauss.json"),
           ("GC", "VQ-VAE, $K=32$", f"{R}/gc_vq32_dest_s1.json", f"{R}/cb_gc_vq32_gauss.json"),
           ("GC", "k-means, $K=16$", f"{R}/gc_kmeans16_dest_s1.json", f"{R}/cb_gc_kmeans16_gauss.json"),
           ("GC", "lattice, $K=16$", f"{R}/gc_lattice16_dest_s1.json", f"{R}/cb_gc_lattice16_gauss.json"),
           ("ETH/UCY", "VQ-VAE, $K=16$", "results/codebook/dest8/eth_dest8_s1.json", f"{R}/main_eth_gauss.json"),
           ("ETH/UCY", "k-means, $K=16$", f"{R}/eth_kmeans16_dest_s1.json", f"{R}/cb_eth_kmeans16_gauss.json"),
           ("ETH/UCY", "lattice, $K=16$", f"{R}/eth_lattice16_dest_s1.json", f"{R}/cb_eth_lattice16_gauss.json")]
    last = None
    for ds, name, prior, bench in cbs:
        if not (os.path.isfile(prior) and os.path.isfile(bench)):
            continue
        p, b = json.load(open(prior)), json.load(open(bench))
        if last is not None and ds != last:
            lines.append("\\midrule")
        last = ds
        lines.append(f"{ds}, {name} & {p['ceiling_own_code']:.3f} & {p['self+people']['ade_top1']:.3f} & {b['safe_median']:g} & "
                     f"{reg(b, 'human prior (argmax log p)'):.3f} & {curve(b, 'Random', 5):.3f} & {curve(b, 'EUBO', 5):.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="paper/tables")
    p.add_argument("--lang", choices=["en", "ko"], default="en")
    args = p.parse_args()
    t = TXT[args.lang]
    hdr = "% Generated by utils/make_review_tables.py from results/codebook/review/\n"
    for name, body in [("shared", shared_table(t)), ("review", review_table(t))]:
        path = os.path.join(args.out_dir, f"{name}.tex")
        open(path, "w").write(hdr + body + "\n")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
