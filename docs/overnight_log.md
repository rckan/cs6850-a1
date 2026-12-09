# Overnight log (Dec 8–9), branch `parity-sweeps-welfare-proofs`

Written by Claude while Rachel slept. Updated as work happened; the morning
summary at the top is written last.

## Morning summary

*(filled in at the end)*

## Ground rules followed

- Everything is on branch `parity-sweeps-welfare-proofs`, branched from `main`
  at 3ce9e54 (your "Add smaller runs of parity sweeps" commit). Nothing pushed
  or merged; `main` untouched.
- Deny rules in `.claude/settings.local.json` (not committed) block push,
  merge, rebase, hard reset, switching to main, `rm -rf`, and edits to
  `a1.tex`, Matthew's sections/scripts and `docs/maximin.md`.
- No new packages installed. (One attempt to `pip install sympy` for a
  symbolic check was blocked by the permission system; I did the check
  without it instead.)

## Timeline

- 00:15 Launched `parity_lambda_grid` (20 draws) then `sweep_parameters`
  (20 draws), detached (`setsid nohup`), sequentially.
- Added `metrics.welfare` / `metrics.welfare_score` + `tests/test_welfare.py`
  (commit f3634ec).
- Wrote `experiments/welfare_sweep.py`; one-draw smoke test passed
  (alpha = 1 reproduced total greedy's seeds in 18/18 cases).
- Wrote `tests/test_propositions.py` and `docs/propositions.md`
  (commits 22b135c and the next one).

## Decisions

1. **Welfare uses the exploratory paper's α convention** (Rahmattalabi et al.:
   α = 1 total, α → −∞ leximin), not the reversed one I first proposed to you.
   The paper already uses it (a1.tex, Section on fairness objectives).
2. **α grid = {1, 0.5, 0, −1, −3, −7, −15}.** α = 1 is a correctness check
   (must equal total greedy); α = 0.5, 0 are mild; −1 … −15 approach leximin
   (at −15 a 2:1 rate ratio is weighted 2^16 ≈ 65,000-fold). Same μ_L ∈ {0.3,
   0.5, 0.7}, k ∈ {5, 10, 20} and draws as the λ grid, so the two are compared
   draw by draw on identical networks and worlds. **[your call]** whether to
   also report welfare on Political Blogs (planned as a stretch item).
3. **Zero rates under welfare greedy.** For α ≤ 0, W = −∞ until every infected
   group has a positive rate. The greedy score is the tuple (number of groups
   with positive rate, W over those groups), which ranks exactly as W once all
   rates are positive. In practice the first seed already gives both groups a
   positive rate.
4. **Dropped proof (c) from the plan** (ceiling-model welfare allocation):
   the exploratory paper already derives it (a1.tex line 119). Replaced by
   Proposition 4 (parity is all-or-nothing in the ceiling model), which builds
   on it instead of repeating it.
5. **Submodularity gadget fixed after a failed check.** My first claim (gadget
   breaks submodularity iff a_v < 1/2 at every p) failed its test at p = 0.3.
   The exact margin is q p² (3q − 2 − 2a_v) with q = 1 − (1 − p)^K for K rumor
   seeds; with one rumor seed it needs p > 2/3, and the K-seed version works
   at every p. The proposition now states this, and the test checks the closed
   form.
6. **Monotonicity with rejection is reported as checked, not proved**
   (exhaustive on 300 random worlds). I could not finish a clean proof.

## Verification

| Check | Result |
|---|---|
| `tests/test_welfare.py` (9 tests) | pass |
| `tests/test_propositions.py` (393 tests, exact enumeration) | pass |
| `tests/test_pareto_ceiling.py` (5 tests) | pass |
| welfare smoke test: α = 1 equals total greedy | 18 / 18 |

## Open questions for you / Matthew

- Proposition 2 is about saved; Proposition 2′ (converted) is shown only near
  p = 1. Worth extending, or is "breaks for both outcomes, at every p for
  saved" enough?
- Matthew's brute-force section says rejection breaks submodularity "even for
  total blocking". Propositions 1–2 now back that up; he may want to cite them.
