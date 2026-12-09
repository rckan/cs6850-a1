"""Section 8's parity vs. maximin table (k=10, mu_L=0.3) over many networks.

No new simulation: reads the multi-draw outputs of parity_pareto (DP greedy at
each lambda, total greedy) and maximin_sweep_acceptance (worst-first, soft-min).
Both call setup(0.3, draw=d), so draw d is the same network, rumor seeds and
worlds in both files; total greedy is checked to agree. PoF, worst rate and gap
are computed per draw, then averaged with 95% t-intervals.

Run after
    python -m experiments.parity_pareto --draws 20
    python -m experiments.maximin_sweep_acceptance --draws 20
with
    python -m experiments.compare_multidraw
"""

import json

from experiments.common import RESULTS, save_table
from experiments.maximin_sweep_acceptance import MU_LOW as MAXIMIN_MUS
from experiments.runner import fmt_ci, mean_ci

MU_LOW, K = 0.3, 10
ROWS = {  # outcome -> methods in table order (as in sections/comparison.tex)
    "converted": ["Total greedy", "DP λ=0.6", "Worst-first greedy", "DP λ=0.7", "DP λ=0.75", "Soft-min greedy", "DP λ=2"],
    "saved": ["Total greedy", "Worst-first greedy", "Soft-min greedy", "DP λ=2"],
}


def summary(r):
    rates = list(r["rates"].values())
    return dict(frac=r["frac"], worst=min(rates), gap=max(rates) - min(rates), n_low=r.get("n_low"))


def per_draw(pareto_row, maximin_row, outcome):
    """{method: dict(n_low, frac, worst, gap)} for one draw."""
    cell = pareto_row["results"][outcome][str(K)]
    i = MAXIMIN_MUS.index(MU_LOW)
    mm = {m: maximin_row["results"][outcome][m][i] for m in ("Total greedy", "Worst-first greedy", "Soft-min greedy")}
    if abs(cell["refs"]["Total greedy"]["frac"] - mm["Total greedy"]["frac"]) > 1e-9:
        raise ValueError("total greedy differs between the two files: not the same draws?")
    stats = {f"DP λ={r['lam']:g}": summary(r) for r in cell["front"]}
    stats.update({m: summary(r) for m, r in mm.items()})  # maximin rows also carry seeds in L
    return stats


def main():
    pareto = json.loads((RESULTS / "parity_pareto_multidraw.json").read_text())
    maximin = json.loads((RESULTS / "maximin_sweep_acceptance_multidraw.json").read_text())
    p_rows = {r["draw"]: r for r in pareto["rows"] if r["mu_low"] == MU_LOW}
    m_rows = dict(enumerate(maximin["rows"]))  # run_tasks keeps task order, and task d is draw d
    draws = sorted(set(p_rows) & set(m_rows))
    table = []
    for o, methods in ROWS.items():
        stats = [per_draw(p_rows[d], m_rows[d], o) for d in draws]
        for m in methods:
            pof = [s["Total greedy"]["frac"] / s[m]["frac"] for s in stats]
            table.append((o, m, fmt_ci(mean_ci([s[m]["n_low"] for s in stats]), 1),
                          *(fmt_ci(mean_ci([s[m][c] for s in stats])) for c in ("frac", "worst", "gap")),
                          fmt_ci(mean_ci(pof), 2)))
    save_table("compare_multidraw", ["outcome", "method", "seeds in L", "total", "worst rate", "gap", "PoF"], table)
    print(f"{len(draws)} draws; wrote figures/compare_multidraw.md")


if __name__ == "__main__":
    main()
