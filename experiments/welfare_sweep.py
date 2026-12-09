"""Welfare seeding W_alpha (roadmap goal 3) against DP greedy and maximin.

Greedy on the isoelastic welfare of Rahmattalabi et al. (metrics.welfare, their
convention: alpha = 1 is total blocking, alpha -> -inf is leximin) at the same
mu_L, budgets and draws as parity_lambda_grid.py. setup() uses the same random
seeds, so every draw here is the same network, rumor seeds, acceptance noise
and worlds as the matching draw there, and the methods can be compared draw by
draw. The question from the roadmap: does some alpha beat both maximin and
loose parity, i.e. reach at least their worst-group rate with a larger total?

alpha = 1 is in the grid as a check: it must pick exactly total greedy's seeds.

Run:  python -m experiments.welfare_sweep [--draws 20] [--processes 8]
      python -m experiments.welfare_sweep --plot-only
Needs results/parity_lambda_grid.json (same --draws) for the comparison.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG
from experiments.maximin_plotting import STYLE, save
from experiments.parity_lambda_grid import KS, LAMBDAS, MU_LOWS, summarize_seeds
from experiments.runner import mean_ci, run_tasks
from fairblock import metrics, seeding

NAME = "welfare_sweep"
ALPHAS = [1.0, 0.5, 0.0, -1.0, -3.0, -7.0, -15.0]
WELFARE_STYLE = dict(color="#1a8f8f", marker="h")
K_PLOT = 10
STATS = ("pof", "frac", "min_rate", "gap", "r_H", "r_L", "n_low")


def one_task(mu_low, draw, alpha):
    """Welfare greedy for one alpha under both outcomes. Runs in a worker process."""
    ctx = setup(mu_low, MAXIMIN_CONFIG, draw=draw)
    out = dict(mu_low=mu_low, draw=draw, alpha=alpha, exposed=ctx["test"].exposed, results={})
    for o in OUTCOMES:
        order = seeding.greedy(ctx["train"], ctx["candidates"], max(KS),
                               lambda s, e: metrics.welfare_score(s, e, alpha), o)
        out["results"][o] = {str(k): summarize_seeds(ctx, order[:k], o) for k in KS}
    return out


def collect(rows, grid_rows):
    """{(outcome, mu, k, label): list over draws of per-draw records}, label in
    ("Total greedy", "Worst-first greedy", ("lam", x), ("alpha", x)). Each record
    holds the method's result plus the same draw's total greedy and worst-first."""
    refs = {(r["mu_low"], r["draw"]): r["results"] for r in grid_rows if r["lam"] is None}
    out = {}

    def add(o, mu, k, label, draw, r):
        ref = refs[(mu, draw)][o]
        out.setdefault((o, mu, k, label), []).append(
            dict(r=r, best=ref["Total greedy"][str(k)], wf=ref["Worst-first greedy"][str(k)]))

    for row in grid_rows:
        for o in OUTCOMES:
            for k in KS:
                if row["lam"] is None:
                    for m in ("Total greedy", "Worst-first greedy"):
                        add(o, row["mu_low"], k, m, row["draw"], row["results"][o][m][str(k)])
                else:
                    add(o, row["mu_low"], k, ("lam", row["lam"]), row["draw"], row["results"][o]["DP greedy"][str(k)])
    for row in rows:
        for o in OUTCOMES:
            for k in KS:
                add(o, row["mu_low"], k, ("alpha", row["alpha"]), row["draw"], row["results"][o][str(k)])
    return out


def stats(records):
    vals = {s: [] for s in (*STATS, "d_worst", "d_frac")}
    for rec in records:
        r, best, wf = rec["r"], rec["best"], rec["wf"]
        vals["pof"].append(best["frac"] / r["frac"] if r["frac"] > 0 else np.nan)
        vals["d_worst"].append(r["min_rate"] - wf["min_rate"])
        vals["d_frac"].append(r["frac"] - wf["frac"])
        vals["r_H"].append(r["rates"]["H"])
        vals["r_L"].append(r["rates"]["L"])
        for s in ("frac", "min_rate", "gap", "n_low"):
            vals[s].append(r[s])
    return {s: mean_ci(v) for s, v in vals.items()}


def dominance(summ, o, mu, k):
    """For each lambda: the alphas whose mean point is at least as good on both
    total and worst-group rate, and strictly better on one (mean Pareto dominance)."""
    out = {}
    for lam in LAMBDAS:
        p = summ[(o, mu, k, ("lam", lam))]
        doms = []
        for a in ALPHAS:
            q = summ[(o, mu, k, ("alpha", a))]
            ge = q["frac"][0] >= p["frac"][0] and q["min_rate"][0] >= p["min_rate"][0]
            gt = q["frac"][0] > p["frac"][0] or q["min_rate"][0] > p["min_rate"][0]
            if ge and gt:
                doms.append(a)
        out[lam] = doms
    return out


def check_alpha_one(rows, grid_rows):
    """alpha = 1 must reproduce total greedy's seeds on every draw, outcome and budget."""
    refs = {(r["mu_low"], r["draw"]): r["results"] for r in grid_rows if r["lam"] is None}
    bad = 0
    for row in rows:
        if row["alpha"] != 1.0:
            continue
        for o in OUTCOMES:
            for k in KS:
                if row["results"][o][str(k)]["seeds"] != refs[(row["mu_low"], row["draw"])][o]["Total greedy"][str(k)]["seeds"]:
                    bad += 1
    return bad


def plot(rows, grid_rows):
    summ = {key: stats(recs) for key, recs in collect(rows, grid_rows).items()}
    n_draws = len({r["draw"] for r in rows})
    fig, axes = plt.subplots(2, len(MU_LOWS), figsize=(7.6, 4.8), gridspec_kw=dict(wspace=0.3, hspace=0.45))
    k = K_PLOT
    for i, o in enumerate(OUTCOMES):
        for j, mu in enumerate(MU_LOWS):
            ax = axes[i, j]
            for fam, grid, style, label in (("lam", LAMBDAS, STYLE["DP greedy"], "DP greedy (λ from 0 to 8)"),
                                            ("alpha", ALPHAS, WELFARE_STYLE, "Welfare greedy (α from 1 to −15)")):
                pts = [summ[(o, mu, k, (fam, x))] for x in grid]
                xs, ys = [p["min_rate"][0] for p in pts], [p["frac"][0] for p in pts]
                ax.plot(xs, ys, color=style["color"], marker=style["marker"], markersize=3.5, linewidth=1,
                        label=label if (i, j) == (0, 0) else None)
                end = f"λ={LAMBDAS[-1]:g}" if fam == "lam" else f"α={ALPHAS[-1]:g}"
                ax.annotate(end, (xs[-1], ys[-1]), xytext=(3, -7 if fam == "lam" else 3), textcoords="offset points",
                            fontsize=5.5, color=style["color"])
            for m in ("Total greedy", "Worst-first greedy"):
                s = summ[(o, mu, k, m)]
                ax.plot(s["min_rate"][0], s["frac"][0], linestyle="none", markersize=6, markerfacecolor="white",
                        markeredgewidth=1.3, color=STYLE[m]["color"], marker=STYLE[m]["marker"],
                        label=m if (i, j) == (0, 0) else None)
            ax.set_title(rf"{o.capitalize()}, $\mu_L$={mu:g}")
            ax.set_xlabel(f"worst group's {o} rate")
            if j == 0:
                ax.set_ylabel(f"fraction of exposed {o}")
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    fig.text(0.5, -0.01, f"k={k}; up and to the right is better on both; means over {n_draws} paired draws "
             "(CIs in the table)", ha="center", fontsize=7, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        mean, half = c
        return f"{mean:.3f} ± {half:.3f}" if np.isfinite(half) else f"{mean:.3f}"

    labels = [("Total greedy", "Total greedy"), ("Worst-first greedy", "Worst-first greedy")]
    labels += [(("alpha", a), f"Welfare α={a:g}") for a in ALPHAS] + [(("lam", l), f"DP greedy λ={l:g}") for l in LAMBDAS]
    table = [(o, mu, k, name, *(fmt(summ[(o, mu, k, key)][s]) for s in (*STATS, "d_worst", "d_frac")))
             for o in OUTCOMES for mu in MU_LOWS for k in KS for key, name in labels]
    save_table(NAME, ["outcome", "mu_L", "k", "method", "PoF", "frac", "worst rate", "gap", "r_H", "r_L", "seeds in L",
                      "worst − worst-first's", "frac − worst-first's"], table)
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write(f"\nMeans ± 95% CI over {n_draws} draws, paired with parity_lambda_grid's draws (same networks "
                "and worlds). PoF = total greedy's total / method's.\n")
        f.write(f"\nCheck: alpha = 1 picked different seeds from total greedy in {check_alpha_one(rows, grid_rows)} "
                f"of {len([r for r in rows if r['alpha'] == 1.0]) * len(OUTCOMES) * len(KS)} cases (should be 0).\n")
        f.write("\n## Which alphas Pareto-dominate each lambda (in means)\n\n| outcome | mu_L | k | λ | dominated by α |\n|---|---|---|---|---|\n")
        for o in OUTCOMES:
            for mu in MU_LOWS:
                for kk in KS:
                    for lam, doms in dominance(summ, o, mu, kk).items():
                        f.write(f"| {o} | {mu:g} | {kk} | {lam:g} | {', '.join(f'{a:g}' for a in doms) or '–'} |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    grid = json.loads((RESULTS / "parity_lambda_grid.json").read_text())
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        tasks = [(mu, d, a) for mu in MU_LOWS for d in range(args.draws) for a in ALPHAS]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=MAXIMIN_CONFIG, mu_lows=MU_LOWS, ks=KS, alphas=ALPHAS, rows=rows))
    draws = {r["draw"] for r in rows}
    if not draws <= {r["draw"] for r in grid["rows"]} or grid["config"] != json.loads(json.dumps(MAXIMIN_CONFIG)):
        raise SystemExit("parity_lambda_grid results do not cover these draws or use a different config; rerun it first")
    plot(rows, grid["rows"])


if __name__ == "__main__":
    main()
