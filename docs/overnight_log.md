# Overnight log (Dec 8–9), branch `parity-sweeps-welfare-proofs`

Written by Claude while Rachel slept, updated as work happened. The morning
summary was written last (about 02:05).

## Morning summary

**State.** 17 commits on `parity-sweeps-welfare-proofs`, branched from `main`
at 3ce9e54. Nothing pushed or merged, and `a1.tex` and Matthew's files are
untouched. All 449 tests pass (1 skip: Political Blogs data not on this
machine). Every experiment ran with 20 draws and passed its cross-check
against earlier results (see Verification).

**What exists now.**

| Piece | Files |
|---|---|
| λ grid (DP greedy at μ_L ∈ {0.3, 0.5, 0.7}, k ∈ {5, 10, 20}) and one-at-a-time parameter sweeps | `figures/parity_lambda_grid.*`, `figures/sweep_parameters.*` |
| Welfare W_α: metric, greedy, sweep paired with the λ grid | `fairblock/metrics.py`, `experiments/welfare_sweep.py`, `figures/welfare_sweep.*` |
| Six propositions with proofs and machine checks | `docs/propositions.md`, `tests/test_propositions.py`, `tests/test_pareto_ceiling.py` |
| Tests of the propositions on the λ grid | `experiments/parity_theory_checks.py`, `figures/parity_theory_checks.*` |
| Local search for parity | `experiments/parity_local_search.py`, `figures/parity_local_search.md` |
| LaTeX drafts, **not** linked from `a1.tex` | `sections/parity_sweeps.tex`, `sections/welfare_localsearch.tex`, `sections/theory_parity.tex`, `sections/parity_sweeps_figures.tex` |

**Main findings (converted outcome unless noted).**

1. **The worst group does best at λ ≈ w_H, not at strict parity.** Its rate
   peaks at λ = 0.7–0.9 in all nine (μ_L, k) settings; there DP greedy matches
   worst-first (λ = 0.7 at μ_L = 0.3, k = 10: PoF 1.53, worst 0.145, vs
   1.56, 0.143) or beats its worst rate slightly (by 0.005–0.012 at k = 10).
   λ = 2, the value used throughout the exploratory paper, is past the peak
   everywhere: from λ = 0.9 to 8 both groups' rates fall while the PoF rises.
2. **Maximin, welfare and moderate parity lie on one trade-off curve.**
   Welfare greedy follows DP greedy's front through worst-first's point
   (α = −7 ≈ worst-first, within noise) but never enters parity's
   leveling-down bend; some α Pareto-dominates DP at λ = 2 and 8 in every
   converted setting at k = 10. No α beats maximin on both axes.
3. **Theory explaining 1–2:** F_λ maximizers are Pareto-optimal iff
   λ < min_c w_c; above w_g parity can prefer a dominated outcome; welfare
   never can (Prop. 3). In the ceiling model parity is all-or-nothing in λ
   (Prop. 4), and diversity constraints cost at most 1/w_H but leave the
   rate ratio at the yield ratio (Prop. 5).
4. **Why greedy has no guarantee:** with full acceptance, blocking is
   submodular (Prop. 1); rejection breaks it at every p, with an exact
   margin q p² (3q − 2 − 2a_v) for a gadget, and only for targets with
   a_v < 1/2, i.e. typically L's nodes (Prop. 2). Monotonicity survives
   rejection (Prop. R, proved).
5. **Robustness:** acceptance spread σ changes nothing. Strict parity fails
   worst when L is small (worst rate 0.179 vs maximin's 0.256 at a 10%
   share, and H becomes the worst group) or p is extreme (at p = 0.12,
   fairness-blind seeding Pareto-dominates strict parity on saved).
   Worst-first's price rises with the number of rumor seeds (1.39 → 1.91);
   soft-min's does not (1.48–1.60).
6. **Moderate parity is robust; strict parity is dominated everywhere.**
   λ = 0.9 has a higher worst converted rate *and* a lower PoF than λ = 2 in
   all 17 parameter-sweep settings (e.g. 0.245 at PoF 1.37 vs 0.179 at 2.08
   with 10% of nodes in L), and is within about ±0.014 of worst-first's
   worst rate except at p = 0.05.
7. **Parity's cost is not a greedy artifact that local search can remove:**
   single swaps barely help (PoF 2.20 → 2.15 at λ = 2). The choice of λ
   matters far more.
8. **Ceiling model, recalibrated:** with each draw's first-seed yields, its
   equal-rate split predicts worst-first's seeds in L within about 2 of 10
   on converted (8.1 vs 8.1 at μ_L = 0.3, k = 10), against 4 of 10 from the
   acceptance-only version; it fails on saved (no shielding).

**Review first, in this order.**

1. `docs/propositions.md`: the proofs (Props. 1, 2, R, 3, 4, 5). Each is
   machine-checked, but the arguments are where a human read matters most.
2. `sections/theory_parity.tex`, `sections/parity_sweeps.tex`,
   `sections/welfare_localsearch.tex`: drafts in the paper's style; every
   number was checked against the `figures/*.md` tables before committing.
3. The **[your call]** items under Decisions.

**Needs you (or you and Matthew).**

- **How the drafts fit the final paper.** Compiled alone in the default
  article layout, the three drafts plus four figures are 11 pages; in the
  paper's dense two-column layout they would be far shorter. Something has
  to be cut or moved to an appendix once you restructure.
- **The old strict-parity framing.** Earlier sections (comparison,
  homophily, Political Blogs) compare maximin with DP at λ = 2. Those
  results still hold, but the new λ grid shows λ = 2 is past parity's best
  point, so the paper should say "strict parity (λ = 2)" rather than
  "parity" in those comparisons. Those sections are partly Matthew's; I did
  not edit them.
- **Welfare on Political Blogs (not run).** The dataset download is refused
  (HTTP 403) for the Python downloader. The loader's error message suggests
  `curl -L -o polblogs.zip https://websites.umich.edu/~mejn/netdata/polblogs.zip && unzip polblogs.zip polblogs.gml -d data`.
  I did not try to work around the refusal; that is your call. Matthew
  presumably has the file.
- **DC in simulation** is still unassigned. I only did the ceiling-model
  result (Prop. 5), since you planned to agree on DC's owner with Matthew.
- `main` has the one-draw λ grid and sweep figures from your commit
  3ce9e54; this branch replaces them with the 20-draw versions.

## Ground rules followed

- Everything is on branch `parity-sweeps-welfare-proofs`. Nothing pushed or
  merged; `main` untouched.
- Deny rules in `.claude/settings.local.json` (not committed) block push,
  merge, rebase, hard reset, switching to main, `rm -rf`, and edits to
  `a1.tex`, Matthew's sections/scripts and `docs/maximin.md`. Matthew's
  `context`, `CFG` (brute force) and `gap`, `mean_degree` (homophily sweep)
  are imported, never edited.
- No new packages installed. One attempt to `pip install sympy` for a
  symbolic check was blocked by the permission system; I did the check
  without it.
- No workaround of the Political Blogs download refusal.

## Timeline

- 00:15 Launched `parity_lambda_grid` then `sweep_parameters` (20 draws each),
  detached, one after the other.
- Added `metrics.welfare` / `metrics.welfare_score` + tests (f3634ec).
- Wrote `experiments/welfare_sweep.py`; one-draw smoke test passed.
- Wrote `tests/test_propositions.py` and `docs/propositions.md` (22b135c,
  31fdf76).
- 00:37 Wrote `experiments/parity_theory_checks.py` (487b8ab).
- 00:43 Wrote `experiments/parity_local_search.py` (00e39b4); smoke test
  reproduces known draw-0 numbers.
- 00:45 Queued, detached: welfare sweep → local search → theory checks.
- 00:46 Drafted `sections/theory_parity.tex` (cea1561).
- 01:21 Both sweeps finished (exit 0); cross-checks passed. Drafted the
  sweeps section (7ff0d7d); three wrong numbers caught and fixed before
  commit.
- Corrected a draft claim the data contradicted ("methods end up with
  r_H ≥ r_L"): true on average for total greedy, worst-first and DP λ ≤ 0.8,
  but strict parity often puts L ahead (24a889e).
- 01:48 Welfare, local search and theory checks finished (exit 0). Added the
  equal-rate seed prediction to the theory checks (b33cc43). Drafted the
  welfare/local-search section (2b01606); four number or wording errors
  caught and fixed before commit.
- 01:50 Political Blogs download refused (403); item skipped.
- Proposition 5 (DC) with brute-force check (ba083bb, 026a108).
- 02:00 Proved monotonicity under rejection, replacing "checked, not
  proved" (5ae9fd4).
- 02:05 Moderate-parity rerun of the parameter sweeps (λ = 0.9); base
  setting reproduces the λ grid exactly (40/40); paragraph and figure added
  to the sweeps draft.

## Decisions

1. **Welfare uses the exploratory paper's α convention** (Rahmattalabi et al.:
   α = 1 total, α → −∞ leximin), not the reversed one I first proposed to you.
2. **α grid = {1, 0.5, 0, −1, −3, −7, −15}.** α = 1 is a correctness check
   (must equal total greedy); −1 … −15 approach leximin. Same μ_L, k and draws
   as the λ grid, so the methods are compared draw by draw on identical
   networks and worlds.
3. **Zero rates under welfare greedy.** For α ≤ 0, W = −∞ until every infected
   group has a positive rate. The greedy score is the tuple (number of groups
   with positive rate, W over those groups), which ranks exactly as W once all
   rates are positive.
4. **Dropped the ceiling-model welfare derivation** from the plan: the
   exploratory paper already has it (a1.tex line 119). Replaced by
   Proposition 4, which builds on it.
5. **Submodularity gadget fixed after a failed check.** My first claim (breaks
   iff a_v < 1/2 at every p) failed its test at p = 0.3. The exact margin is
   q p² (3q − 2 − 2a_v), q = 1 − (1 − p)^K; one rumor seed needs p > 2/3, K
   rumor seeds work at every p.
6. **Monotonicity under rejection:** first only checked (300 random worlds),
   later proved by induction on time (Proposition R).
7. **Local search design.** Best-improvement single swaps on F_λ from DP
   greedy's seeds, until no swap helps (cap 30). Small graphs: exhaustive
   optimum for k = 2, 3 only (k = 4 would take ~8× longer). SBM: μ_L = 0.3,
   k = 10, λ ∈ {1, 2}. **[your call]** whether a multi-start or 2-swap
   search is worth adding; I do not expect it to change the conclusion.
8. **Dominance test for Prop. 3:** another method must be at least as good for
   both groups and better by more than 0.005 for one, on the same draw.
9. **w_H stated as 0.83** in the new drafts (20-draw mean), not the
   exploratory network's 0.82.
10. **DP greedy in the parameter sweeps uses λ = 2,** matching the homophily
    sweep. Given finding 1, I also reran DP greedy at λ = 0.9 on the same
    settings and draws (`experiments/parity_moderate_sweeps.py`, about 10
    min); it only adds results, so you can drop it.

## Verification

| Check | Result |
|---|---|
| Full test suite | 449 passed, 1 skipped (Political Blogs data missing; pre-existing) |
| Welfare: α = 1 picks exactly total greedy's seeds | 360 / 360 cases |
| λ grid reproduces Experiment C (`parity_pareto`) at draw 0, μ_L = 0.3, k = 10 | 16 / 16 identical seed sets and totals |
| Parameter-sweep base = homophily sweep at ratio 0.2 (Matthew's table) | identical to every printed digit (40 values) |
| Local search: DP greedy's shortfall on small graphs = brute-force section's table | all 8 rows identical (means, CIs, % optimal) |
| Local search: DP greedy on the SBM = λ grid at λ = 1, 2 | identical (PoF 2.114, 2.197) |
| Moderate-parity rerun: base setting = λ grid at λ = 0.9, μ_L = 0.3, k = 10 | 40 / 40 identical seed sets and totals |
| Prop. 2 closed form vs exact enumeration with the simulator | K ∈ {1, 2, 3}, 5 values of p, 4 of a_v; to 1e-9 |
| Props. 3, 4, 5 vs brute force / random instances | Prop. 3: 9000 + 1000; Prop. 4: 2000; Prop. 5: 2000 |
| Prop. R (monotonicity) exhaustive per world | 300 random worlds |
| Every number in the three LaTeX drafts vs the `figures/*.md` tables | checked; 7 errors found and fixed before commit |
| Drafts compile (scratch wrapper; only `sec:brute` unresolved, defined in a1.tex) | yes |

## Open questions for you / Matthew

- Proposition 2 is shown for saved at every p; the converted counterexample
  (2′) only near p = 1. Is that enough for the paper?
- Matthew's brute-force section says rejection breaks submodularity "even for
  total blocking"; Propositions 1–2 now prove it, and he may want to cite
  them.
- The yield-matrix item (goal 2, unassigned) overlaps with finding 7: the
  within-group yields already predict the converted seed split well, so the
  matrix version mainly needs to fix saved (shielding).
