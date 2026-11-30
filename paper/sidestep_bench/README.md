# Sidestep paper

LaTeX sources of the preprint (`main.tex`) and its supplement (`supp.tex`); build with `tectonic main.tex` and
`tectonic supp.tex`. The compiled PDFs are in `docs/sidestep/`.

| Folder | Content | Written by |
|---|---|---|
| `sections/`, `supp/*.tex` | the text; numbers appear only as macros | by hand |
| `numbers/macros.tex` | every number of the text | `scripts/bench/cvpr_numbers.py` |
| `numbers/route_orca.tex` | the Route-ORCA paragraph's numbers | `scripts/bench/route_orca_numbers.py` |
| `tables/` | table rows | `scripts/bench/cvpr_numbers.py` |
| `figures/` | result figures | `scripts/bench/cvpr_numbers.py` |
| `figures/teaser_scenarios.*`, `figures/overview.*` | Figures 1 and 2 (SVG, PDF, PNG) | `scripts/figures/sidestep_diagrams.py` |
| `supp/tables/`, `supp/figures/` | the supplement's later sections | `scripts/bench/make_paper.sh` |
| `plans/` | analysis plans, written before their runs | by hand (timestamps and hashes in `plans/README.md`) |

`figures/teaser.pdf` and `figures/teaser_bench.pdf` are earlier versions of Figure 1 and are not used by `main.tex`.

The runs, the servers they need and the map from each figure and table to its script are in
[SIDESTEP.md](../../SIDESTEP.md). The logs of every run are released
([Hugging Face](https://huggingface.co/datasets/mehmetkeremturkcan/sidestep-logs)); with them,
`cvpr_numbers.py` regenerates `numbers/` and `tables/` without the simulator.

## Statistics

- Rates have 95% Wilson intervals. Paired comparisons within a track use exact McNemar tests and 95% bootstrap intervals
  over episodes, Holm-adjusted within each family of comparisons.
- Comparisons pooled over the goal and language tracks resample whole scenes and use a scene-level sign-flip
  permutation test (`cvpr_numbers.cluster_bootstrap`, `cvpr_numbers.cluster_perm_p`).
- Main effects of the interface's components are within-episode contrasts with t-intervals over episodes
  (`scripts/bench/factorial.py`); the pre-specified logistic random-intercept model is `factorial.glmm_effects`.
- Equivalence uses two one-sided tests (90% bootstrap interval within the planned margin of 10 points).
