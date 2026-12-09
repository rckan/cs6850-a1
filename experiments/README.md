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
- `parity_moderate_sweeps`: DP greedy at λ = 0.9 on the parameter sweeps' settings
  and draws, compared draw by draw with the stored λ = 2 results. Needs
  `results/sweep_parameters.json` (about 10 min on 20 cores).

Exact checks of the propositions are tests: `pytest tests/test_propositions.py
tests/test_pareto_ceiling.py tests/test_welfare.py` (about 4 min).

### Multi-draw reruns of the exploratory experiments

`parity_sweep_acceptance`, `parity_sweep_budget`, `parity_pareto`,
`maximin_sweep_acceptance`, `maximin_sweep_budget` and `maximin_fragility` take
`--draws N` (and `--processes`, `--plot-only`). Without it (`--draws 1`) they
run on the exploratory network and write exactly the same outputs as before.
With `--draws 20` they write `<name>_multidraw` figures and tables (mean ± 95%
CI over 20 networks) next to the originals, so the paper's figures are not
overwritten. `parity_pareto` keeps its own setting (μ_L = 0.3, k = 10) in
multi-draw mode; the λ sweep at other μ_L and k is `parity_lambda_grid`.
`runner.aggregate(rows)` averages any nested per-draw result into `[mean, half]`
leaves; `runner.fmt_ci` prints one.

`compare_multidraw` rebuilds Section 8's parity vs. maximin table from the
`parity_pareto` and `maximin_sweep_acceptance` multi-draw results (no new
simulation; draw d is the same network in both).

### Rumor-origin sweep

`python -m experiments.sweep_rumor_origin --draws 20` fixes how many of the 5
rumor seeds start in L (0 to 5), via the `rumor_in_low` config key that
`common.setup` understands, and keeps the rest of the exploratory setup. Writes
`figures/sweep_rumor_origin.*`.

### Why shielding fails on Political Blogs

`python -m experiments.shielding_ladder {ladder,r_sweep,all} --draws 20` tests
whether shielding breaks once a rumor can keep spreading inside L on its own
(L's within-group branching factor `graphs.within_group_r` above 1). `ladder`
steps from the base SBM to Political Blogs one change at a time, through
synthetic look-alikes in `fairblock.graphs` (`block_matched_sbm`,
`degree_corrected_sbm`, `rewire_within_blocks`); `r_sweep` changes only L's
internal edge probability on the base SBM. Each task also records the
"shieldable share", L's saved rate when every non-rumor node of H is seeded.
The four Political Blogs-sized steps take about 4 min per draw on one core, so
`ladder --draws 20` is about 45 min on 8 cores.

### Diversity constraints (goal 3)

`python -m experiments.dc_sweep --draws 20` runs diversity-constraint greedy
(`seeding.dc_greedy`: each group at least the rate its size share of the budget
gets it alone) next to total and worst-first greedy, at the acceptance sweep's
μ_L and k = 10 (draw d is the same instance as in `maximin_sweep_acceptance`).
The figure's markdown table ends with the ceiling model's closed-form PoF and
seeds in L for DC and maximin (`fairblock.ceiling`). Welfare is `welfare_sweep`
above.

### Yield-matrix model (goal 2)

`python -m experiments.yield_matrix` (a few minutes) calibrates β_gh (nodes of
h saved/converted per seed in g) on the instances of `sweep_homophily` and
`maximin_sweep_acceptance --draws 20`, predicts the maximin split and PoF, and
compares them with the measured worst-first numbers and the ceiling model. Needs
those two results files. Two calibrations: first-seed yields (as planned) and
budget-k yields (per-seed yield of k seeds placed together in g).

### email-Eu-core (goal 1, many communities)

`python -m experiments.email_eu_fragility --draws 20` (about 30 min on 8 cores):
maximin over finer real partitions of SNAP email-Eu-core (H/L, then the m
largest departments with the rest merged, up to all 42). Each draw picks random
departments as L (≈30% of members). `graphs.load_email_eu()` reads
`data/email-Eu-core*.txt.gz` (git-ignored), downloading them on first use.

`brute_force_small` now also finds the optimum for welfare (`metrics.welfare_score`,
α = 0, −3) and DC and writes a second figure, `brute_force_small_welfare_dc`.
