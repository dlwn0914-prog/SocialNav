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
        "shared_cap": "Users who share a preference. Symmetric: dense users of Table~\\ref{tab:regret} (population mean 0). Human: "
                      "$\\theta^\\ast \\propto \\mathcal{N}(m\\,e_{\\text{human}}, I)$, of whom 84\\% ($m=1$) or 98\\% ($m=2$) prefer the more "
                      "human-like path. Human + detour: mean of length $m$ along $(e_{\\text{human}} - e_{\\text{detour}})/\\sqrt2$, so that 76\\% "
                      "($m=1$) or 92\\% ($m=2$) prefer human-like paths and, independently, small detours. Shared $\\hat\\theta$: Bradley--Terry "
                      "fit on the other 199 users' answers (one random question in each of their 10 query situations). EUBO-shared: EUBO with "
                      "the shared $\\hat\\theta$ as prior mean. Simple regret on held-out situations after five queries; paired differences "
                      "with 95\\% bootstrap CI over users; $^\\dagger$: CI excludes 0.",
        "shared_main_cap": "Users who share a preference (Grand Central; ETH/UCY in Appendix, Table~\\ref{tab:shared}). Symmetric: the "
                           "dense users of Table~\\ref{tab:regret}. Human: $\\theta^\\ast \\propto \\mathcal{N}(m\\,e_{\\text{human}}, I)$; "
                           "human + detour: the mean also favours small detours (share of users who prefer human-like paths in "
                           "parentheses). Shared $\\hat\\theta$: fit on the other 199 users' answers; EUBO-shared starts each user's "
                           "posterior at it. Simple regret on held-out situations; last column: EUBO-shared after five queries "
                           "$-$ shared $\\hat\\theta$ (95\\% CI; $^\\dagger$: excludes 0).",
        "pop": "Users", "sym": "symmetric", "hum": "human", "hd": "human + detour",
        "c_prior": "prior", "c_shared": "shared $\\hat\\theta$", "c_pop": "pop.\\ mean $\\theta^\\ast$", "c_eubo": "EUBO", "c_eubos": "EUBO-shared",
        "c_d1": "EUBO-shared $-$ shared", "c_d0": "EUBO $-$ shared", "c_d2": "EUBO-shared $-$ EUBO",
        "review_cap": "Query rules and bootstrap. (a) Knowledge-gradient queries (KG) against EUBO and InfoGain, paired regret "
                      "differences with 95\\% bootstrap CI over users. (b) EUBO $-$ Random at five queries with users only resampled and "
                      "with users and test pedestrians resampled (two-way). $^\\dagger$: CI excludes 0.",
        "cb_cap": "Codebooks on the same pipeline (k-means on the training deviations; lattice: smooth lateral offsets of $\\pm$0.67 and "
                  "$\\pm$2\\,m times along-track offsets of $-$2.4, $-$1.2, 0 and +1.2\\,m at 4.8\\,s). Coverage: ADE of the nearest code to "
                  "held-out paths; prior: ADE of the prior's top code; safe: median safe candidates per situation; simple regret (dense "
                  "users) within each codebook's own safe set, which is not comparable across codebooks.",
        "kg": "(a) Query rule", "boot": "(b) Bootstrap",
        "cb_cols": "codebook & coverage ADE [m] & prior ADE [m] & safe & regret: prior & Random 5 q & EUBO 5 q",
        "user_boot": "users", "two_way": "two-way",
    },
    "ko": {
        "shared_cap": "선호를 공유하는 사용자. 대칭: Table~\\ref{tab:regret}의 밀집 사용자(모집단 평균 0). 인간: "
                      "$\\theta^\\ast \\propto \\mathcal{N}(m\\,e_{\\text{human}}, I)$로, 84\\%($m=1$) 또는 98\\%($m=2$)가 더 인간과 유사한 경로를 "
                      "선호한다. 인간 + 우회: 평균이 $(e_{\\text{human}} - e_{\\text{detour}})/\\sqrt2$ 방향으로 길이 $m$이어서 76\\%($m=1$) 또는 "
                      "92\\%($m=2$)가 인간과 유사한 경로를, 그리고 독립적으로 작은 우회를 선호한다. 공유 $\\hat\\theta$: 다른 199명의 답변(각자의 "
                      "질문 상황 10개마다 무작위 질문 하나)에 적합한 Bradley--Terry. EUBO-공유: 공유 $\\hat\\theta$를 사전분포 평균으로 쓰는 EUBO. "
                      "다섯 질문 후 학습에 쓰지 않은 상황에서의 단순 regret; 쌍대 차이와 사용자에 대한 95\\% 부트스트랩 CI; $^\\dagger$: CI가 0을 배제.",
        "shared_main_cap": "선호를 공유하는 사용자(Grand Central; ETH/UCY는 Appendix, Table~\\ref{tab:shared}). 대칭: Table~\\ref{tab:regret}의 "
                           "밀집 사용자. 인간: $\\theta^\\ast \\propto \\mathcal{N}(m\\,e_{\\text{human}}, I)$; 인간 + 우회: 평균이 작은 우회도 "
                           "선호한다(괄호: 인간과 유사한 경로를 선호하는 사용자 비율). 공유 $\\hat\\theta$: 다른 199명의 답변에 적합; EUBO-공유는 "
                           "각 사용자의 사후분포를 그것에서 시작한다. 학습에 쓰지 않은 상황에서의 단순 regret; 마지막 열: 다섯 질문 후 EUBO-공유 "
                           "$-$ 공유 $\\hat\\theta$(95\\% CI; $^\\dagger$: 0을 배제).",
        "pop": "사용자", "sym": "대칭", "hum": "인간", "hd": "인간 + 우회",
        "c_prior": "사전분포", "c_shared": "공유 $\\hat\\theta$", "c_pop": "모집단 평균 $\\theta^\\ast$", "c_eubo": "EUBO", "c_eubos": "EUBO-공유",
        "c_d1": "EUBO-공유 $-$ 공유", "c_d0": "EUBO $-$ 공유", "c_d2": "EUBO-공유 $-$ EUBO",
        "review_cap": "질문 규칙과 부트스트랩. (a) 지식 기울기 질문(KG)과 EUBO, InfoGain의 쌍대 regret 차이, 사용자에 대한 95\\% 부트스트랩 CI. "
                      "(b) 다섯 질문에서의 EUBO $-$ Random, 사용자만 재표집한 경우와 사용자와 테스트 보행자를 함께 재표집한 경우(이원). "
                      "$^\\dagger$: CI가 0을 배제.",
        "cb_cap": "같은 파이프라인에서의 코드북(k-means: 학습 편차에 대해; 격자: 4.8\\,s에서 매끄러운 측방 오프셋 $\\pm$0.67, $\\pm$2\\,m와 진행 방향 "
                  "오프셋 $-$2.4, $-$1.2, 0, +1.2\\,m의 조합). 커버리지: 학습에 쓰지 않은 경로에 대한 가장 가까운 코드의 ADE; 사전분포: 사전분포 "
                  "최상위 코드의 ADE; 안전: 상황당 안전 후보 수의 중앙값; 각 코드북 자신의 안전 집합 안에서의 단순 regret(밀집 사용자; 코드북 간 비교 불가).",
        "kg": "(a) 질문 규칙", "boot": "(b) 부트스트랩",
        "cb_cols": "코드북 & 커버리지 ADE [m] & 사전분포 ADE [m] & 안전 & regret: 사전분포 & Random 5 q & EUBO 5 q",
        "user_boot": "사용자", "two_way": "이원",
    },
}

# user populations: (file stem, kind, m, share preferring human-like paths)
POPS = [("main_{ds}_gauss", "sym", None, None), ("shift1_{ds}", "hum", 1, 84), ("shift2_{ds}", "hum", 2, 98),
        ("shiftHD1_{ds}", "hd", 1, 76), ("shiftHD2_{ds}", "hd", 2, 92)]


def fmt_ci(x, dag=True):
    m, lo, hi = x
    d = "$^\\dagger$" if dag and (lo > 0 or hi < 0) else ""
    s = lambda v: f"{v:+.3f}".replace("-", "$-$")  # noqa: E731
    return f"{s(m)}{d} \\scriptsize{{[{s(lo)}, {s(hi)}]}}"


def reg(d, row):
    return d["rows"][row]["regret"][0]


def curve(d, m, q):
    return d["curves"][m][str(q)]["regret"][0]


def _pop_label(t, kind, m, share):
    return t[kind] if m is None else f"{t[kind]}, $m={m}$ ({share}\\%)"


def shared_table(t):
    """Appendix: every dataset x user population, one row each."""
    cols = ["c_prior", "c_shared", "c_pop", "c_eubo", "c_eubos", "c_d1", "c_d0", "c_d2"]
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{t['shared_cap']}}}", "\\label{tab:shared}",
             "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(cols) + "}",
             "\\toprule", t["pop"] + " & " + " & ".join(t[c] for c in cols) + " \\\\", "\\midrule"]
    for k, (ds, name) in enumerate(DS):
        if k:
            lines.append("\\midrule")
        for stem, kind, m, share in POPS:
            p = f"{R}/{stem.format(ds=ds)}"
            J = json.load(open(p + ".json"))
            vals = [f"{reg(J, 'human prior (argmax log p)'):.3f}", f"{reg(J, SHARED_ROW):.3f}", f"{reg(J, 'population mean theta*'):.3f}",
                    f"{curve(J, 'EUBO', 5):.3f}", f"{curve(J, 'EUBO-shared', 5):.3f}",
                    fmt_ci(_pair(p + ".npz", "EUBO-shared", 5, "Shared", 0)), fmt_ci(_pair(p + ".npz", "EUBO", 5, "Shared", 0)),
                    fmt_ci(_pair(p + ".npz", "EUBO-shared", 5, "EUBO", 5))]
            lines.append(f"{name}, {_pop_label(t, kind, m, share)} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def shared_main_table(t):
    """Main text: Grand Central only."""
    cols = ["c_prior", "c_shared", "c_eubo", "c_eubos", "c_d1"]
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{t['shared_main_cap']}}}", "\\label{tab:shared_main}",
             "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "c" * len(cols) + "}",
             "\\toprule", t["pop"] + " & " + " & ".join(t[c] for c in cols[:2]) + " & " + t["c_eubo"] + ", 5 q & "
             + t["c_eubos"] + ", 5 q & " + t["c_d1"] + " \\\\", "\\midrule"]
    for stem, kind, m, share in POPS:
        p = f"{R}/{stem.format(ds='gc')}"
        J = json.load(open(p + ".json"))
        lines.append(f"{_pop_label(t, kind, m, share)} & {reg(J, 'human prior (argmax log p)'):.3f} & {reg(J, SHARED_ROW):.3f} & "
                     f"{curve(J, 'EUBO', 5):.3f} & {curve(J, 'EUBO-shared', 5):.3f} & "
                     f"{fmt_ci(_pair(p + '.npz', 'EUBO-shared', 5, 'Shared', 0))} \\\\")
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
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(lines)


def codebook_table(t):
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{t['cb_cap']}}}", "\\label{tab:codebook}",
             "\\setlength{\\tabcolsep}{4pt}", "\\small", "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%", "\\begin{tabular}{lcccccc}", "\\toprule",
             t["cb_cols"] + " \\\\", "\\midrule"]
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
    for name, body in [("shared", shared_table(t)), ("shared_main", shared_main_table(t)), ("review", review_table(t)),
                       ("codebook", codebook_table(t))]:
        path = os.path.join(args.out_dir, f"{name}.tex")
        open(path, "w").write(hdr + body + "\n")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
