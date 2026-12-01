# Manuscript (OpenReview, deadline extended to 12/2)

NeurIPS 2026 style (`neurips_2026.sty`, the course venue allows the official NeurIPS or CVPR template; anonymous by default). There is no LaTeX on the lab server, so upload the `paper/` folder to Overleaf (main file `main.tex`).

`\todo{...}` (red) marks text still to write or check; none is left.

| File | Content | Numbers from |
|---|---|---|
| sections/abstract.tex | Abstract (revised 12/1 after the review) | as below |
| sections/method.tex, sections/regret.tex | Codebook, safety filter, features, BT + EUBO, simple-regret definition | — |
| tables/regret.tex, tables/agreement.tex | Q1/Q2: Random / AQ / InfoGain / EUBO / DPO / DPO+EUBO questions | results/codebook/infogain/ |
| tables/robust.tex | users outside the model (appendix) | results/codebook/robust/ |
| tables/generator.tex | Q3: Crowd-FM original selector, Crowd-FM vs VQ-VAE × Random / AQ / EUBO | results/codebook/generator/ |
| tables/closed_loop.tex | Q4: closed-loop replay | results/codebook/closed_loop/*_safe_c0.5.json |
| figures/fig_regret.pdf | SR_n vs number of queries | utils/plot_regret_curves.py |
| figures/fig_architecture.pdf | Fig. 1 framework diagram | utils/figure_architecture.py |
| figures/fig_overview.pdf | Fig. 2 pipeline on a real situation | utils/figure_overview.py |
| tables/shared_main.tex, tables/shared.tex | users who share a preference, shared-θ baselines (main text: GC; appendix: both datasets) | results/codebook/review/{main,shift1,shift2}_*.{json,npz} |
| tables/review.tex, tables/codebook.tex | KG query rule and two-way bootstrap; codebook ablation (k-means, lattice, K) (appendix) | results/codebook/review/ |
| sections/appendix.tex | Agreement table, ETH destination horizon | results/codebook/{dpo,style,dest8}/ |

Regenerate the tables and figure after a rerun (review tables: `utils/make_review_tables.py --out-dir paper/tables --lang en`, and `--out-dir paper_ko/tables --lang ko`):

    PYTHONPATH=. .venv/bin/python utils/make_paper_tables.py --out-dir paper/tables
    PYTHONPATH=. .venv/bin/python utils/plot_regret_curves.py --out paper/figures/fig_regret
