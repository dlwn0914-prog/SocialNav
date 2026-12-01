# Learning Individual Walking-Style Preferences for Crowd Navigation from a Few Pairwise Queries

Course project: reproduction of an existing method, its critique, an improvement, and experiments.

- **Reproduced method:** Crowd-FM (Singha et al., arXiv:2602.06698). Reproduction code, fixes and results:
  [`repro_crowdfm/`](repro_crowdfm/) (closed-loop benchmark) and `utils/crowdfm_hlp_check.py` (offline check); paper Sec. 3.
- **Our method:** a codebook of human walking behaviours supplies safe candidate paths, and a Bayesian Bradley–Terry preference
  learned from a few A/B questions chooses among them.
- **Manuscript:** `paper/` (English, NeurIPS 2026 template, main file `main.tex`) and `paper_ko/` (Korean translation).
- **Regenerate the paper's tables and figure** from the committed results:

      PYTHONPATH=. python utils/make_paper_tables.py --out-dir paper/tables
      PYTHONPATH=. python utils/make_review_tables.py --out-dir paper/tables --lang en
      PYTHONPATH=. python utils/plot_regret_curves.py --out paper/figures/fig_regret

## Where things are

| Paper part | Code | Results |
|---|---|---|
| Sec. 3 Reproducing Crowd-FM | `repro_crowdfm/` (see its README), `utils/crowdfm_hlp_check.py` (offline HLP) | `repro_crowdfm/results/`, `results/codebook/generator/crowdfm_hlp.json` |
| Codebook (VQ-VAE) and data prior | `utils/train_traj_vqvae.py`, `utils/train_code_prior.py`, `src/preference/traj_vqvae.py` | `results/codebook/*.pt`, `goalfix/`, `dest8/` |
| Preference learning, EUBO / InfoGain / KG queries | `src/preference/bayesian_query.py`, `src/preference/active_query.py`, `src/preference/dpo.py` | |
| Q1/Q2 simple regret, DPO, users outside the model | `utils/style_preference_benchmark.py` | `results/codebook/{infogain,robust,seeds}/` |
| Users who share a preference, KG, codebook ablation, two-way bootstrap | `utils/style_preference_benchmark.py --shared --dump`, `utils/fixed_codebook.py`, `utils/review_analysis.py`, `utils/make_review_tables.py` | `results/codebook/review/` |
| Q3 Crowd-FM vs codebook candidates | `utils/generator_comparison.py`, `repro_crowdfm/extract_real_candidates.py` | `results/codebook/generator/` |
| Q4 closed-loop replay | `utils/closed_loop_2d.py` | `results/codebook/closed_loop/` |
| Tables and figures | `utils/make_paper_tables.py`, `utils/make_review_tables.py`, `utils/plot_regret_curves.py`, `utils/figure_*.py` | `paper/tables/`, `paper/figures/` |

## Environment

Python 3.13 with `requirements.txt` plus `torch`, `numpy`, `scikit-learn`, `cvxpy` (CPU is enough for everything except
`repro_crowdfm/`, which needs the Crowd-FM ROS Noetic container with a GPU). Run scripts from the repository root with
`PYTHONPATH=.`.

## Data

Not included (licenses of the original datasets). Download Grand Central (OpenTraj annotations) and ETH/UCY, then build
the trajectory datasets:

    PYTHONPATH=. python utils/build_gc_traj_dataset.py --out /path/to/grandcentral/traj_codebook.npz
    PYTHONPATH=. python utils/build_ethucy_traj_dataset.py --out /path/to/ethucy/traj_codebook.npz

## Reproducing the main results

The trained codebooks and priors used in the paper are committed (`results/codebook/vq16.pt`,
`results/codebook/ethucy_vq16.pt`, `results/codebook/goalfix/gc_dest_s1.pt`, `results/codebook/dest8/eth_dest8_s1.pt`).
To retrain:

    PYTHONPATH=. python utils/train_traj_vqvae.py --codes 16 --out results/codebook/vq16.pt
    PYTHONPATH=. python utils/train_code_prior.py --ckpt results/codebook/vq16.pt --goal dest --min-dest-t 12 \
        --people-input summary --seed 1 --out results/codebook/goalfix/gc_dest_s1.json

Q1/Q2 (one run per dataset x user type; `--users sparse` for sparse users, ETH/UCY with
`--prior results/codebook/dest8/eth_dest8_s1.pt`), about 5 minutes each on CPU:

    PYTHONPATH=. python utils/style_preference_benchmark.py --prior results/codebook/goalfix/gc_dest_s1.pt --users gauss \
        --methods Random,ActiveQuery,EUBO,InfoGain,DPO,DPO-EUBO --dpo-beta 0.3 --dpo-steps 1000 \
        --out results/codebook/infogain/gc_gauss.json

Adding `--shared --dump results/codebook/review/main_gc_gauss.npz` reproduces the same numbers and also the shared-preference
baselines; `--users shifted --user-shift 1` gives users who share a preference; `--methods Random,EUBO,InfoGain,KG` the
knowledge-gradient comparison. Then:

    PYTHONPATH=. python utils/make_paper_tables.py --out-dir paper/tables
    PYTHONPATH=. python utils/make_review_tables.py --out-dir paper/tables --lang en
    PYTHONPATH=. python utils/plot_regret_curves.py --out paper/figures/fig_regret

Q3 needs the Crowd-FM candidates (`repro_crowdfm/extract_real_candidates.py`, 900 scenes, not included: 74 MB);
Q4 (closed loop; ETH/UCY: `--dataset eth --episode-splits 1,2 --starts-per-person 3`; `--users sparse` for sparse users):

    PYTHONPATH=. python utils/closed_loop_2d.py --episodes 300 --ladder 1,0.5,0 --safe-terminal \
        --out results/codebook/closed_loop/gc_gauss_safe_c0.5.json

---

This repository is a fork of [SocialNav](https://github.com/AMAP-EAI/SocialNav); the upstream README is in [README_SocialNav.md](README_SocialNav.md). Apart from moving the upstream README there (unchanged), the project only adds files; no upstream file, including `transformers/`, is modified (checked with `git diff --diff-filter=MD b958f06 HEAD`).
