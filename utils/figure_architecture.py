#!/usr/bin/env python
"""Architecture figure (paper/figures/fig_architecture.pdf): the framework
as a block diagram, from the pedestrian data to the executed path.

  offline      pedestrian trajectories -> VQ-VAE codebook + prior p(code | s)
  per situation  decode K paths -> safety filter C(s) -> style features phi
  query phase  (a few query situations) EUBO pair -> user's A/B answer ->
               Bayesian Bradley-Terry posterior, repeated n times
  deployment   (new situations) execute argmax_{k in C(s)} theta_hat . phi

The small path fans are the real decoded codes of the GC codebook from a
1.2 m/s start (unsafe ones in the filter box are an illustrative subset).

Usage:
    PYTHONPATH=. .venv/bin/python utils/figure_architecture.py --out paper/figures/fig_architecture
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch

from src.preference.traj_vqvae import TrajVQVAE

INK, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#e4e3df", "#c9c8c2"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FILL, FILL_Q, FILL_D = "#f6f5f2", "#eef4fc", "#ecf8f2"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="VQ-VAE checkpoint (default: the one behind the GC prior)")
    p.add_argument("--prior", default="results/codebook/goalfix/gc_dest_s1.pt")
    p.add_argument("--out", default="paper/figures/fig_architecture")
    args = p.parse_args()

    ck_path = args.ckpt or torch.load(args.prior, weights_only=False)["args"]["ckpt"]
    ck = torch.load(ck_path, weights_only=False)
    vq = TrajVQVAE(horizon=6, num_codes=ck["args"]["codes"], latent=ck["args"]["latent"])
    vq.load_state_dict(ck["state_dict"])
    vq.eval()
    with torch.no_grad():
        dev = vq.decode_codes().numpy()
    t = 0.8 * np.arange(1, dev.shape[1] + 1)
    paths = np.stack([1.2 * t, np.zeros_like(t)], -1)[None] + dev  # (K, H, 2), x ahead, y left
    paths = np.concatenate([np.zeros((len(paths), 1, 2)), paths], 1)
    unsafe = set(np.argsort(paths[:, -1, 1])[-4:]) | {int(np.argmin(paths[:, -1, 0]))}  # illustrative

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    ax.set_xlim(0, 182)
    ax.set_ylim(0, 60)
    ax.set_aspect("equal")
    ax.axis("off")
    LINE, T, S = 0.6, 7.0, 6.0

    def group(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=color, ec="none", zorder=0))
        ax.text(x + 1.4, y + h - 1.2, label, ha="left", va="top", fontsize=S + 0.5, color=INK, zorder=3)

    def box(x, y, w, h, title=None, sub=None, edge=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="white", ec=edge, lw=LINE, zorder=1))
        if title:
            ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=T, color=INK, zorder=3)
        if sub:
            ax.text(x + w / 2, y + 1.3, sub, ha="center", va="bottom", fontsize=S, color=INK, zorder=3)

    def arrow(a, b, color=INK, lw=LINE + 0.1):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=4))

    def fan(cx, cy, scale, colors):
        for k in range(K):
            pts = paths[k]
            ax.plot(cx - pts[:, 1] * scale, cy + pts[:, 0] * scale, color=colors[k], lw=0.7,
                    solid_capstyle="round", zorder=3)
        ax.add_patch(plt.Circle((cx, cy), 0.75, color=INK, zorder=5))

    K = len(paths)

    # (a) offline
    group(0, 0, 33, 60, "(a) Offline", "#f2f1ee")
    box(2, 35, 29, 18, "Pedestrian data", "GC, ETH/UCY")
    for i, off in enumerate(np.linspace(-7, 7, 6)):
        yy = np.linspace(40.0, 47.5, 14)
        ax.plot(16.5 + off + 1.0 * np.sin(yy * 0.7 + i), yy, color=MUTED, lw=0.5, zorder=2)
    box(2, 2, 29, 28, "VQ-VAE codebook", "+ prior $p(\\mathrm{code}\\mid s)$")
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 0.85, K))
    for k in range(K):  # the K codes as a 2 x 8 grid
        r, c = divmod(k, 8)
        ax.add_patch(plt.Rectangle((5.0 + c * 3.0, 17.0 + (1 - r) * 3.0), 2.6, 2.6, color=shades[k], lw=0, zorder=3))
    ax.text(16.5, 14.0, f"$K={K}$ codes", ha="center", va="top", fontsize=S, color=INK, zorder=3)
    arrow((16.5, 35), (16.5, 30))

    # (b) candidate generation
    group(35, 0, 74, 60, "(b) Candidates in every situation $s$", "#f2f1ee")
    box(37, 2, 22, 48, "Decode", f"all {K} codes")
    fan(48, 12.5, 2.4, {k: BLUE for k in range(K)})
    box(62, 2, 22, 48, "Safety filter", "$\\mathcal{C}(s)$")
    fan(73, 12.5, 2.4, {k: (FAINT if k in unsafe else BLUE) for k in range(K)})
    box(87, 2, 20, 48, "Style features", "$\\phi(s,k)\\in\\mathbb{R}^5$")
    for i, (f, v) in enumerate(zip(["side", "front", "yield", "detour", "human"], [0.5, -0.7, 0.3, -0.4, 0.8])):
        y = 39 - i * 5.6
        ax.text(97.0, y, f, ha="right", va="center", fontsize=S, style="italic", color=INK, zorder=3)
        ax.plot([101.5, 101.5], [y - 2.0, y + 2.0], color=MUTED, lw=0.4, zorder=3)
        ax.add_patch(plt.Rectangle((101.5, y - 1.3), v * 4.5, 2.6, color=MUTED, lw=0, zorder=3))
    arrow((31, 14), (37, 22))
    arrow((59, 26), (62, 26))
    arrow((84, 26), (87, 26))

    # (c) preference elicitation
    group(111, 21, 71, 39, "(c) Elicitation: $n\\approx5$ query situations", "#e9f0f9")
    box(113, 37, 32, 14.5, "EUBO", "$\\mathrm{argmax}_{i,j}\\ \\mathbb{E}\\,[\\max(u_i,u_j)]$", edge=BLUE)
    box(151, 37, 29, 14.5, "User", None, edge=BLUE)
    ax.add_patch(plt.Circle((157.0, 44.6), 1.3, color=INK, zorder=3))  # person glyph
    ax.add_patch(FancyBboxPatch((154.6, 39.0), 4.8, 4.0, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=INK, ec="none", zorder=3))
    for x0, col, lab, k in [(166.0, BLUE, "A", 0), (174.5, ORANGE, "B", 1)]:
        pts = paths[[int(np.argmax(paths[:, -1, 1])), int(np.argmin(paths[:, -1, 1]))][k]]
        pts = pts - pts[0]
        ax.plot(x0 - pts[:, 1] * 0.75, 41.5 + pts[:, 0] * 0.75, color=col, lw=1.0, zorder=3)
        ax.text(x0, 39.8, lab, color=col, fontsize=S, fontweight="bold", ha="center", va="center", zorder=3)
    arrow((145, 44.2), (151, 44.2), color=BLUE)
    box(113, 23, 67, 9.5, None, None, edge=BLUE)
    ax.text(146.5, 27.75, "Bayesian Bradley–Terry posterior $p(\\theta\\mid\\mathcal{D})$",
            ha="center", va="center", fontsize=T, color=INK, zorder=3)
    arrow((165, 37), (165, 32.5), color=BLUE)
    ax.text(166, 34.8, "answer", fontsize=S - 0.5, color=BLUE, ha="left", va="center")
    arrow((126, 32.5), (126, 37), color=BLUE)
    ax.text(125, 34.8, "update", fontsize=S - 0.5, color=BLUE, ha="right", va="center")

    # (d) deployment
    group(111, 0, 71, 19, "(d) Deployment: new situations", "#e8f5ee")
    box(113, 1.6, 67, 11.5, None, None, edge=AQUA)
    ax.text(146.5, 7.35, "execute $\\hat k(s)=\\mathrm{argmax}_{k\\in\\mathcal{C}(s)}\\ \\hat\\theta^{\\top}\\phi(s,k)$",
            ha="center", va="center", fontsize=T, color=INK, zorder=3)
    arrow((172, 23), (172, 13.1), color=AQUA)
    ax.text(173, 16.5, "$\\hat\\theta$", fontsize=S, color=INK, ha="left", va="center")

    # features feed both
    arrow((107, 40), (113, 44.2), color=BLUE)
    arrow((107, 12), (113, 7.35), color=AQUA)

    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(f"saved {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
