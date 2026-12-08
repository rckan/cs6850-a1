"""One-at-a-time sweeps of the parameters held fixed so far (roadmap goal 1).

Each sweep varies one parameter from the exploratory setup and keeps the rest:
  low_share  fraction of nodes in L (n = 500, homophily p_out/p_in = 0.2 and
             expected mean degree held at the exploratory network's values)
  sigma      acceptance spread within a group
  p          IC edge probability
  n_rumor    number of rumor seeds
The base setup (low_share 0.3, sigma 0.1, p 0.08, 5 rumor seeds, mu_L = 0.3,
k = 10) is run once and shared by all four sweeps. Each (setting, draw) is an
independent network, rumor seeds, acceptance noise and set of worlds; results
are means over draws with 95% t confidence intervals. Methods and statistics
are those of the homophily sweep (sweep_homophily.py).

Run:  python -m experiments.sweep_parameters [--draws 20] [--processes 8]
      python -m experiments.sweep_parameters --plot-only
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, seed_sets
from experiments.maximin_plotting import STYLE, save
from experiments.plotting import line_ci
from experiments.runner import mean_ci, run_tasks
from experiments.sweep_homophily import gap, mean_degree
from fairblock import graphs

NAME = "sweep_parameters"
MU_LOW = 0.3
K = 10
N = MAXIMIN_CONFIG["n_high"] + MAXIMIN_CONFIG["n_low"]
RATIO = MAXIMIN_CONFIG["p_out"] / MAXIMIN_CONFIG["p_in"]
METHODS = ("Total greedy", "DP greedy", "Worst-first greedy", "Soft-min greedy")
FAIR = METHODS[1:]

# name: (values, base value, axis label)
SWEEPS = {
    "low_share": ([0.1, 0.2, 0.3, 0.5], MAXIMIN_CONFIG["n_low"] / N, "share of nodes in L"),
    "sigma": ([0.0, 0.05, 0.1, 0.2, 0.3], MAXIMIN_CONFIG["sigma"], r"acceptance spread $\sigma$"),
    "p": ([0.05, 0.065, 0.08, 0.1, 0.12], MAXIMIN_CONFIG["p"], "IC edge probability p"),
    "n_rumor": ([1, 2, 5, 10, 20], MAXIMIN_CONFIG["n_rumor"], "number of rumor seeds"),
}
STATS = ("pof", "frac", "min_rate", "gap", "r_L", "n_low")


def config(param, value):
    """MAXIMIN_CONFIG with one parameter changed (param=None: the base setup)."""
    cfg = dict(MAXIMIN_CONFIG)
    if param == "low_share":
        cfg["n_low"] = int(round(N * value))
        cfg["n_high"] = N - cfg["n_low"]
        cfg["p_in"], cfg["p_out"] = graphs.sbm_probs(cfg["n_high"], cfg["n_low"], RATIO, mean_degree(MAXIMIN_CONFIG))
    elif param is not None:
        cfg[param] = value
    return cfg


def one_task(param, value, draw):
    """Every method under both outcomes for one setting and draw. Runs in a worker process."""
    ctx = setup(MU_LOW, config(param, value), draw=draw)
    groups = ctx["groups"]
    out = dict(param=param, value=value, draw=draw, exposed=ctx["test"].exposed, results={})
    for o in OUTCOMES:
        seeds = seed_sets(ctx, [K], o, METHODS, config(param, value))
        res = {}
        for m in METHODS:
            s = seeds[m][K]
            r = measure(ctx["test"], s, o)
            res[m] = dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"],
                          gap=gap(r["rates"], ctx["test"].exposed), n_low=int((groups[s] == "L").sum()), seeds=s)
        out["results"][o] = res
    return out


def rows_for(rows, param, value):
    """Rows of one setting; the base value of every sweep reads the shared base runs."""
    if value == SWEEPS[param][1]:
        return [r for r in rows if r["param"] is None]
    return [r for r in rows if r["param"] == param and r["value"] == value]


def summarize(rows):
    """{(param, outcome, method): {stat: [(mean, half) per value]}}."""
    out = {}
    for param, (values, _, _) in SWEEPS.items():
        for o in OUTCOMES:
            for m in METHODS:
                stats = {s: [] for s in STATS}
                for v in values:
                    vals = {s: [] for s in STATS}
                    for row in rows_for(rows, param, v):
                        r, best = row["results"][o][m], row["results"][o]["Total greedy"]["frac"]
                        vals["pof"].append(best / r["frac"] if r["frac"] > 0 else np.nan)
                        vals["r_L"].append(r["rates"]["L"] if row["exposed"]["L"] > 0 else np.nan)
                        for s in ("frac", "min_rate", "gap", "n_low"):
                            vals[s].append(r[s])
                    for s in STATS:
                        stats[s].append(mean_ci(vals[s]))
                out[(param, o, m)] = stats
    return out


def plot(rows):
    summ = summarize(rows)
    panels = [("pof", "saved", "PoF (saved)"), ("pof", "converted", "PoF (converted)"),
              ("min_rate", "saved", "worst saved rate"), ("min_rate", "converted", "worst converted rate")]
    fig, axes = plt.subplots(len(panels), len(SWEEPS), figsize=(7.6, 7.2), sharey="row",
                             gridspec_kw=dict(wspace=0.12, hspace=0.25))
    for j, (param, (values, base, xlabel)) in enumerate(SWEEPS.items()):
        for i, (stat, o, ylabel) in enumerate(panels):
            ax = axes[i, j]
            for m in METHODS:
                if stat == "pof" and m not in FAIR:
                    continue
                line_ci(ax, values, *zip(*summ[(param, o, m)][stat]), STYLE[m], m)
            if stat == "pof":
                ax.axhline(1, color="#52514e", linewidth=0.8, linestyle=":")
            ax.axvline(base, color="#52514e", linewidth=0.6, linestyle="--")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == len(panels) - 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)
    n_draws = len({r["draw"] for r in rows})
    handles, labels = axes[2, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.text(0.5, 0.025, rf"$\mu_L$={MU_LOW}, k={K}; dashed line = exploratory setting; {n_draws} draws, bands = 95% CI",
             ha="center", fontsize=7, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        mean, half = c
        return f"{mean:.3f} ± {half:.3f}" if np.isfinite(half) else f"{mean:.3f}"

    table = [(param, v, o, m, *(fmt(summ[(param, o, m)][s][i]) for s in STATS))
             for param, (values, _, _) in SWEEPS.items() for o in OUTCOMES for m in METHODS for i, v in enumerate(values)]
    save_table(NAME, ["parameter", "value", "outcome", "method", "PoF", "frac", "worst rate", "gap", "r_L", "seeds in L"], table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        settings = [(None, None)] + [(p, v) for p, (vals, base, _) in SWEEPS.items() for v in vals if v != base]
        tasks = [(p, v, d) for p, v in settings for d in range(args.draws)]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=MAXIMIN_CONFIG, sweeps={p: s[0] for p, s in SWEEPS.items()}, mu_low=MU_LOW, k=K,
                             methods=METHODS, rows=rows))
    plot(rows)


if __name__ == "__main__":
    main()
