# Experiments

One script per experiment, each importing from `fairblock`. Scripts write raw
numbers to `results/` (git-ignored) and final plots to `figures/` (committed,
included in the paper).

Name scripts by owner to avoid conflicts, e.g. `parity_sweep_acceptance.py`,
`maximin_sweep_acceptance.py`. Run from the repo root:

```
python -m experiments.parity_sweep_acceptance
```

## Project infrastructure (multi-draw runs)

- `common.setup(mu_low, cfg, draw=0, graph=None)`: `draw` picks an independent
  replicate (new SBM, rumor seeds, acceptance noise, worlds; every seed shifts by
  100·draw). `draw=0` is exactly the exploratory paper's setup. Pass
  `graph=(G, groups)` to run on a fixed network instead of the SBM.
- `runner.run_tasks(fn, tasks)` runs `fn(*task)` over all cores (keep `fn` at
  module level); `runner.mean_ci(values)` gives the mean and 95% t-interval
  half-width.
- `plotting.line_ci(ax, x, mean, half, style, label)` draws a mean line with a CI band.
- `fairblock.graphs`: `sbm_fixed_degree` / `sbm_probs` (homophily at fixed mean
  degree), `karate_club(low=...)`, `load_polblogs(low=...)`. Political Blogs is
  read from `data/polblogs.gml` (git-ignored). If it is missing, the loader
  tries to download it; if that fails, its error message gives a curl command
  to fetch it by hand.

Example: `python -m experiments.sweep_homophily --draws 20` (about 8 min on 8
cores; `--draws 2` for a quick check, `--plot-only` to redraw).

Other multi-draw sweeps (same flags: `--draws`, `--processes`, `--plot-only`):

- `parity_lambda_grid`: DP greedy's λ sweep (Experiment C) at μ_L ∈ {0.3, 0.5, 0.7}
  and k ∈ {5, 10, 20}, with total greedy and worst-first greedy as references
  on the same draws (about 30 min on 20 cores).
- `sweep_parameters`: one-at-a-time sweeps of the share of nodes in L, acceptance
  spread σ, IC probability p and the number of rumor seeds, with the homophily
  sweep's methods; the base setting is run once and shared (about 35 min on 20 cores).
- `welfare_sweep`: greedy on the isoelastic welfare W_α (α ∈ {1, 0.5, 0, −1, −3,
  −7, −15}) on the λ grid's draws, compared draw by draw with DP greedy,
  total greedy and worst-first. Needs `results/parity_lambda_grid.json`
  (about 25 min on 20 cores).
- `parity_theory_checks`: tests Propositions 3–4 (`docs/propositions.md`) on the
  λ grid; needs `results/parity_lambda_grid.json` (about 1 min).
- `parity_local_search`: swap local search from DP greedy's seeds, against the
  exhaustive optimum on the brute-force section's 34-node instances and against
  DP greedy on the 500-node SBM (about 15 min on 20 cores).

Exact checks of the propositions are tests: `pytest tests/test_propositions.py
tests/test_pareto_ceiling.py tests/test_welfare.py` (about 4 min).
- `parity_moderate_sweeps`: DP greedy at λ = 0.9 on the parameter sweeps' settings
  and draws, compared draw by draw with the stored λ = 2 results. Needs
  `results/sweep_parameters.json` (about 10 min on 20 cores).
