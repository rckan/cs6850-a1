# Project status

Who is working on what. Put your name next to an item before you start it, and move it to Done when it is merged.

Goal numbers refer to [roadmap.tex](../roadmap.tex).

## In progress / open

| Objective | Goal | Owner |
|---|---|---|
| Welfare on Political Blogs | 3 | unassigned (data download blocked here, see docs/overnight_log.md) |
| Final report write-up | – | unassigned |

## Done

| Objective | Goal | Owner |
|---|---|---|
| Multi-draw infrastructure (20 SBM draws, 95% CIs) | 1 | Matthew |
| Homophily sweep | 1 | Matthew |
| Political Blogs loader and core comparison | 1 | Matthew |
| Brute-force comparison of greedy vs. optimal seeding | 4 | Matthew |
| Diversity constraints (DC): simulation (`experiments/dc_sweep.py`, 20 draws) + ceiling-model comparison; result: DC rarely binds (spillover), PoF ≈ 1.00 for μ_L ≥ 0.3 | 3 | Matthew |
| Add welfare and DC to the brute-force gap comparison | 4 | Matthew |
| Yield-matrix model $\beta_{gh}$ (first-seed and budget-k calibrations, homophily + acceptance sweeps); result: captures shielding on saved, beats the ceiling model on converted when groups are separated, overshoots seeds in L elsewhere | 2 | Matthew |
| Multi-draw reruns of the exploratory experiments (`--draws`) + parity vs. maximin table over draws | 1 | Matthew |
| Why shielding fails on Political Blogs: ladder of look-alikes and an $R_L$ sweep (`experiments/shielding_ladder.py`, 20 draws); result: heavy-tailed degrees push $R_L$ to ≈3.5, so the rumor spreads inside L on its own and blocking in H can save at most ≈0.37 of L; the degree-corrected SBM reproduces the blogs' saved gap (0.44), and on the SBM shielding breaks down past $R_L≈1$ | 1 | Matthew |
| Rumor-origin sweep: vary the fraction of rumor seeds in $L$ (tests the Political Blogs explanation) | 1 | Matthew |
| Welfare $W_\alpha$: greedy in simulation (SBM, 20 draws, paired with the λ grid) | 3 | Rachel |
| Diversity constraints (DC): ceiling-model result (Prop. 5 in docs/propositions.md) | 3 | Rachel |
| Remaining sweeps: group-size ratio, acceptance spread $\sigma$, IC probability, number of rumor seeds (+ λ = 0.9 rerun) | 1 | Rachel |
| Parity $\lambda$ sweep at other $\mu_L$ and $k$ | 1 | Rachel |
| Non-submodularity: counterexamples and $a_v \equiv 1$ result (Props. 1–2 in docs/propositions.md) | 4 | Rachel |
| Monotonicity under rejection (Prop. R) | – | Rachel |
| Parity theory: Pareto threshold and all-or-nothing parity (Props. 3–4) + checks on the λ grid | – | Rachel |
| Local search for parity (is parity's cost a greedy artifact?) | 4 | Rachel |
| Exploratory paper: parity experiments, derivations and section | – | Rachel |
| Exploratory paper: maximin experiments and section | – | Matthew |
| Exploratory paper: shared model setup, editing and formatting | – | Rachel, Matthew |
