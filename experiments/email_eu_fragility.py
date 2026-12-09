"""Maximin fragility on a real network with many labelled communities (roadmap goal 1):
SNAP email-Eu-core, 986 members of a research institution in 42 departments.

Semi-synthetic, like Political Blogs: the network and the department labels are real,
acceptance is not. In each draw a random set of departments forms the low-acceptance
group L, filled up to about L_SHARE of the members, and a_v ~ clip(N(mu_g, sigma^2), 0, 1)
as everywhere else. Each draw also has new rumor seeds and worlds. The graph is much
denser than the SBM (mean degree 32.6), so the IC probability is lowered to p = 0.035,
which gives about the same rumor reach (about 41% of nodes with 5 rumor seeds).

Maximin is then taken over finer and finer real partitions: the H/L split itself, then
the m largest departments each on its own with the rest merged into "other", up to all
42 departments (many have only a handful of members). This replaces the Louvain
resolution of maximin_fragility with labels that were not fitted to the graph.

The candidate pool is the usual top-degree H/L pool plus each department's
highest-degree member. Total greedy does not depend on the partition and runs once.

Run:  python -m experiments.email_eu_fragility --draws 20 [--processes 8]   (about 30 min on 8 cores)
      python -m experiments.email_eu_fragility --plot-only
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, relabel, seed_sets
from experiments.maximin_plotting import MUTED, STYLE, save
from experiments.plotting import line_cells
from experiments.runner import aggregate, cli, fmt_ci, run_tasks
from fairblock import graphs, seeding

NAME = "email_eu_fragility"
MU_LOW = 0.3
K = 10
L_SHARE = 0.3
CFG = dict(MAXIMIN_CONFIG, p=0.035)
TOP_M = [1, 4, 9, 19, 41]  # departments kept separate; + "other" -> 2, 5, 10, 20, 42 groups (41 + 1 = all 42)
PARTITIONS = ["H/L"] + [f"top {m}" for m in TOP_M]
METHODS = ("Total greedy", "Worst-first greedy", "Greedy on M", "Soft-min greedy")
FAIR = METHODS[1:]


def low_departments(dept, draw):
    """Random departments, in random order, until they hold at least L_SHARE of the members."""
    rng = np.random.default_rng(1000 + draw)
    ids, sizes = np.unique(dept, return_counts=True)
    chosen, count = [], 0
    for i in rng.permutation(len(ids)):
        if count >= L_SHARE * len(dept):
            break
        chosen.append(int(ids[i]))
        count += sizes[i]
    return chosen


def partition(dept, name):
    if name == "H/L":
        return None
    m = int(name.split()[1])
    ids, sizes = np.unique(dept, return_counts=True)
    keep = set(ids[np.argsort(-sizes, kind="stable")][:m].tolist())
    return np.array([f"d{d:02d}" if d in keep else "other" for d in dept])


def one_task(draw):
    G, dept = graphs.load_email_eu()
    low = low_departments(dept, draw)
    groups = np.where(np.isin(dept, low), "L", "H")
    ctx = setup(MU_LOW, CFG, draw=draw, graph=(G, groups))
    extra = []
    for d in np.unique(dept):
        members = [v for v in np.flatnonzero(dept == d).tolist() if v not in ctx["S_N"]]
        if members:
            extra += seeding.top_degree(G, members, 1)
    ctx = dict(ctx, candidates=list(dict.fromkeys(ctx["candidates"] + extra)))
    out = dict(draw=draw, low_departments=low, L_share=float((groups == "L").mean()), results={o: {m: [] for m in METHODS} for o in OUTCOMES})
    total_seeds = {o: seed_sets(ctx, [K], o, ["Total greedy"])["Total greedy"][K] for o in OUTCOMES}
    for name in PARTITIONS:
        labels = partition(dept, name)
        lab = groups if labels is None else labels
        train = ctx["train"] if labels is None else relabel(ctx["train"], labels)
        test = ctx["test"] if labels is None else relabel(ctx["test"], labels)
        for o in OUTCOMES:
            seeds = seed_sets(ctx, [K], o, FAIR, CFG, train=train, groups=lab)
            seeds["Total greedy"] = {K: total_seeds[o]}
            for m in METHODS:
                s = seeds[m][K]
                r = measure(test, s, o)
                r.pop("rates")  # department labels differ in number per partition; keep the summary only
                out["results"][o][m].append(dict(partition=name, n_groups=len(set(lab.tolist())), seeds=s,
                                                 n_low=int((groups[s] == "L").sum()), **r))
    return out


def plot_multi(agg, n_draws):
    results = agg["results"]
    x = np.arange(len(PARTITIONS))
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True, gridspec_kw=dict(wspace=0.32))
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            rs = results[o][m]
            line_cells(axes[row, 0], x, [r["min_rate"] for r in rs], STYLE[m], m)
            line_cells(axes[row, 1], x, [r["frac"] for r in rs], STYLE[m], m)
        axes[row, 0].set_ylabel(f"worst group's {o} rate")
        axes[row, 1].set_ylabel(f"fraction of exposed {o}")
    n_inf = [r["n_infected"][0] for r in results[OUTCOMES[0]][METHODS[0]]]
    ticks = ["H/L"] + [f"{m + 1}\n({n:.0f})" for m, n in zip(TOP_M, n_inf[1:])]
    for ax in axes.flat:
        ax.set_xticks(x, ticks)
    for ax in axes[1]:
        ax.set_xlabel("groups: H/L, then departments (mean infected)")
    axes[0, 0].set_title(rf"Maximin value M, k={K}, $\mu_L$={MU_LOW}")
    axes[0, 1].set_title("Total blocked")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.04, f"email-Eu-core, {n_draws} draws of L departments, rumor seeds and worlds; bands = 95% CI",
             ha="center", fontsize=7, color=MUTED)
    save(fig, NAME)

    rows = [(o, m, r["partition"], fmt_ci(r["n_groups"], 0), fmt_ci(r["n_infected"], 1), fmt_ci(r["min_rate"]),
             fmt_ci(r["n_zero"], 2), fmt_ci(r["frac"]), fmt_ci(r["n_low"], 1))
            for o in OUTCOMES for m in METHODS for r in results[o][m]]
    save_table(NAME, ["outcome", "method", "partition", "groups", "infected", "M", "infected at 0", "frac", "seeds in L"], rows)


if __name__ == "__main__":
    args = cli()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        rows = run_tasks(one_task, [(d,) for d in range(max(args.draws, 2))], processes=args.processes)
        save_json(NAME, dict(config=CFG, mu_low=MU_LOW, k=K, l_share=L_SHARE, partitions=PARTITIONS, rows=rows))
    plot_multi(aggregate(rows), len(rows))
