"""Rumor-origin sweep (roadmap goal 1), in the style of sweep_homophily.

Fixes how many of the 5 rumor seeds start in L (0..5; exploratory: uniform over
all nodes, about 1.5 in L on average) via the rumor_in_low config key that
common.setup understands, and keeps the rest of the exploratory setup (500-node
SBM with p_out/p_in = 0.2, mu_L = 0.3, k = 10). Political Blogs suggested rumor
origin matters as much as homophily. The other one-parameter sweeps (group
size, sigma, IC p, number of rumor seeds) are in sweep_parameters.py.

Every (value, draw) pair is an independent network, rumor seeds, acceptance noise
and set of worlds. Rates, gaps and the worst group are over infected groups only.

Run:  python -m experiments.sweep_rumor_origin [--draws 20] [--processes 8]
      python -m experiments.sweep_rumor_origin --plot-only
Writes results/sweep_rumor_origin.json and figures/sweep_rumor_origin.{png,pdf,md}.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, seed_sets
from experiments.maximin_plotting import MUTED, STYLE, save
from experiments.plotting import line_ci
from experiments.runner import fmt_ci, mean_ci, run_tasks
from experiments.sweep_homophily import FAIR, METHODS, gap

MU_LOW = 0.3
K = 10
NAME = "sweep_rumor_origin"
VALUES = [0, 1, 2, 3, 4, 5]
LABEL = "rumor seeds in L (of 5)"


def config(x):
    return dict(MAXIMIN_CONFIG, rumor_in_low=x)


def one_task(x, draw):
    """Every method under both outcomes on one network. Runs in a worker process."""
    cfg = config(x)
    ctx = setup(MU_LOW, cfg, draw=draw)
    groups, exposed = ctx["groups"], ctx["test"].exposed
    out = dict(x=x, draw=draw, exposed=exposed, n_nodes=len(groups),
               rumor_in_low=int((groups[ctx["S_N"]] == "L").sum()), results={})
    for o in OUTCOMES:
        seeds = seed_sets(ctx, [K], o, METHODS, cfg)
        res = {}
        for m in METHODS:
            s = seeds[m][K]
            r = measure(ctx["test"], s, o)
            res[m] = dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"], n_infected=r["n_infected"],
                          gap=gap(r["rates"], exposed), n_low=int((groups[s] == "L").sum()), seeds=s)
        out["results"][o] = res
    return out


STATS = ("pof", "min_rate", "gap", "frac", "r_L", "n_low")


def summarize(rows, values):
    """{outcome: {method: {stat: [(mean, half) per value]}}} plus per-value exposure stats."""
    summary = {o: {m: {st: [] for st in STATS} for m in METHODS} for o in OUTCOMES}
    for o in OUTCOMES:
        for m in METHODS:
            for x in values:
                sel = [r for r in rows if r["x"] == x]
                for st in STATS:
                    vals = []
                    for row in sel:
                        r, best = row["results"][o][m], row["results"][o]["Total greedy"]["frac"]
                        if st == "pof":
                            vals.append(best / r["frac"] if r["frac"] > 0 else np.nan)
                        elif st == "r_L":
                            vals.append(r["rates"]["L"] if row["exposed"]["L"] > 0 else np.nan)
                        else:
                            vals.append(r[st])
                    summary[o][m][st].append(mean_ci(vals))
    net = []
    for x in values:
        sel = [r for r in rows if r["x"] == x]
        net.append(dict(
            x=x,
            exposed=mean_ci([sum(r["exposed"].values()) / r["n_nodes"] for r in sel]),
            w_L=mean_ci([r["exposed"]["L"] / sum(r["exposed"].values()) for r in sel]),
            L_infected=float(np.mean([r["exposed"]["L"] > 0 for r in sel])),
            rumor_in_low=mean_ci([r["rumor_in_low"] for r in sel]),
        ))
    return summary, net


def plot(rows):
    values = VALUES
    summary, net = summarize(rows, values)
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6), sharex=True, gridspec_kw=dict(wspace=0.38))
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            s = summary[o][m]
            if m in FAIR:
                line_ci(axes[row, 0], values, *zip(*s["pof"]), STYLE[m], m)
            line_ci(axes[row, 1], values, *zip(*s["min_rate"]), STYLE[m], m)
            line_ci(axes[row, 2], values, *zip(*s["n_low"]), STYLE[m], m)
        axes[row, 0].axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
        axes[row, 0].set_ylabel(f"price of fairness ({o})")
        axes[row, 1].set_ylabel(f"worst group's {o} rate")
        axes[row, 2].set_ylabel("seeds in L")
    for ax in axes[1]:
        ax.set_xticks(values, [f"{v:g}" for v in values])
        ax.set_xlabel(LABEL)
    n_draws = len({r["draw"] for r in rows})
    axes[0, 0].set_title("Price of fairness (vs. total greedy)")
    axes[0, 1].set_title("Worst-group rate")
    axes[0, 2].set_title(f"Seeds in L (of {K})")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.01, rf"$\mu_L$={MU_LOW}, k={K}; {n_draws} draws, bands = 95% CI",
             ha="center", fontsize=7, color=MUTED)
    name = NAME
    save(fig, name)

    cols = ("pof", "frac", "min_rate", "gap", "r_L", "n_low")
    table = [(o, m, f"{x:g}", *(fmt_ci(summary[o][m][st][i]) for st in cols))
             for o in OUTCOMES for m in METHODS for i, x in enumerate(values)]
    save_table(name, ["outcome", "method", "rumor_in_low", "PoF", "frac", "worst rate", "gap", "r_L", "seeds in L"], table)
    with open(FIGURES / f"{name}.md", "a") as f:
        f.write(f"\n| rumor_in_low | share of nodes exposed | L exposure share | draws with L infected | rumor seeds in L |\n|---|---|---|---|---|\n")
        for n in net:
            f.write(f"| {n['x']:g} | {fmt_ci(n['exposed'])} | {fmt_ci(n['w_L'])} | {n['L_infected']:.2f} | {fmt_ci(n['rumor_in_low'], 2)} |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        tasks = [(x, d) for x in VALUES for d in range(args.draws)]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=MAXIMIN_CONFIG, values=VALUES, mu_low=MU_LOW, k=K, methods=METHODS, rows=rows))
    plot(rows)


if __name__ == "__main__":
    main()
