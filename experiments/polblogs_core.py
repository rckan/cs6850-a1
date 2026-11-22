"""Core comparison on a real network: Political Blogs (Adamic & Glance, 2004).

The exploratory head-to-head (k = 10, mu_L = 0.3; total greedy, strict DP,
worst-first and soft-min greedy, under saved and converted) rerun on the
1,222-blog largest component, with links made undirected. Each side in turn
is the low-acceptance group L. The network is fixed; each draw is new rumor
seeds, acceptance noise and train/test worlds. Results are means over draws
with 95% t confidence intervals.

The IC probability is 0.05 (not 0.08): it makes the rumor reach about 46% of
blogs, close to the SBM's 43%; 0.08 reaches 57%.

Run:  python -m experiments.polblogs_core [--draws 20] [--processes 8]
      python -m experiments.polblogs_core --plot-only
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, seed_sets
from experiments.maximin_plotting import STYLE, save
from experiments.runner import mean_ci, run_tasks
from fairblock import graphs, metrics

NAME = "polblogs_core"
CFG = dict(MAXIMIN_CONFIG, p=0.05)
MU_LOW = 0.3
K = 10
LOW_SIDES = ("conservative", "liberal")
METHODS = ("Total greedy", "DP greedy", "Worst-first greedy", "Soft-min greedy")
FAIR = METHODS[1:]


def gap(rates, exposed):
    r = [rates[g] for g in metrics.infected(exposed)]
    return max(r) - min(r) if r else 0.0


def one_task(low, draw):
    G, groups = graphs.load_polblogs(low=low)
    ctx = setup(MU_LOW, CFG, draw=draw, graph=(G, groups))
    deg = dict(G.degree())
    out = dict(low=low, draw=draw, exposed=ctx["test"].exposed, results={})
    for o in OUTCOMES:
        seeds = seed_sets(ctx, [K], o, METHODS, CFG)
        res = {}
        for m in METHODS:
            s = seeds[m][K]
            r = measure(ctx["test"], s, o)
            res[m] = dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"],
                          gap=gap(r["rates"], ctx["test"].exposed),
                          n_low=int((groups[s] == "L").sum()), seeds=s,
                          mean_degree=float(np.mean([deg[v] for v in s])))
        out["results"][o] = res
    return out


def network_stats():
    """Structure of each side (same for every draw)."""
    G, groups = graphs.load_polblogs(low="conservative")
    deg = np.array([d for _, d in sorted(G.degree())])
    cross = sum(groups[u] != groups[v] for u, v in G.edges)
    stats = dict(n=G.number_of_nodes(), m=G.number_of_edges(), cross_share=cross / G.number_of_edges(),
                 max_degree=int(deg.max()), median_degree=float(np.median(deg)))
    for g, side in (("L", "conservative"), ("H", "liberal")):
        idx = np.flatnonzero(groups == g)
        internal = G.subgraph(idx.tolist()).number_of_edges()
        stats[side] = dict(n=len(idx), mean_degree=float(deg[idx].mean()),
                           internal_edges=internal,
                           density=internal / (len(idx) * (len(idx) - 1) / 2),
                           cross_per_node=float(np.mean([sum(groups[u] != g for u in G[v]) for v in idx])))
    return stats


STATS = ("pof", "frac", "min_rate", "gap", "r_H", "r_L", "n_low", "mean_degree", "overlap")


def summarize(rows):
    """{low: {outcome: {method: {stat: (mean, half)}}}}."""
    out = {}
    for low in LOW_SIDES:
        sel = [r for r in rows if r["low"] == low]
        out[low] = {}
        for o in OUTCOMES:
            out[low][o] = {}
            for m in METHODS:
                vals = {st: [] for st in STATS}
                for r in sel:
                    x, best = r["results"][o][m], r["results"][o]["Total greedy"]
                    vals["pof"].append(best["frac"] / x["frac"] if x["frac"] > 0 else np.nan)
                    vals["frac"].append(x["frac"])
                    vals["min_rate"].append(x["min_rate"])
                    vals["gap"].append(x["gap"])
                    vals["r_H"].append(x["rates"]["H"])
                    vals["r_L"].append(x["rates"]["L"])
                    vals["n_low"].append(x["n_low"])
                    vals["mean_degree"].append(x["mean_degree"])
                    vals["overlap"].append(len(set(x["seeds"]) & set(best["seeds"])))
                out[low][o][m] = {st: mean_ci(v) for st, v in vals.items()}
    return out


LOW_MARK = {"conservative": dict(fillstyle="full"), "liberal": dict(fillstyle="none")}


def plot(rows, stats):
    s = summarize(rows)
    n_draws = len({r["draw"] for r in rows})
    panels = (("pof", "price of fairness", FAIR), ("min_rate", "worst group's rate", METHODS),
              ("n_low", f"seeds in L (of {K})", METHODS))
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.0), gridspec_kw=dict(wspace=0.38, hspace=0.45))
    for row, o in enumerate(OUTCOMES):
        for col, (st, label, methods) in enumerate(panels):
            ax = axes[row, col]
            for i, m in enumerate(methods):
                for j, low in enumerate(LOW_SIDES):
                    mean, half = s[low][o][m][st]
                    ax.errorbar(i + (j - 0.5) * 0.3, mean, yerr=0 if np.isnan(half) else half,
                                color=STYLE[m]["color"], marker=STYLE[m]["marker"], markersize=5,
                                linestyle="none", capsize=2, **LOW_MARK[low])
            ax.set_xticks(range(len(methods)), [m.replace(" greedy", "") for m in methods], rotation=30, ha="right")
            ax.set_xlim(-0.6, len(methods) - 0.4)
            if st == "pof":
                ax.axhline(1, color="#52514e", linewidth=0.8, linestyle=":")
            ax.set_ylabel(f"{label} ({o})")
    axes[0, 0].set_title("Price of fairness")
    axes[0, 1].set_title("Worst-group rate")
    axes[0, 2].set_title("Seeds in low group")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#52514e", marker="o", linestyle="none", **LOW_MARK[low],
                      label=f"L = {low}") for low in LOW_SIDES]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.06, rf"Political Blogs (1,222 blogs), $\mu_L$={MU_LOW}, k={K}, p={CFG['p']}; "
             f"{n_draws} draws per side, bars = 95% CI", ha="center", fontsize=7, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        mean, half = c
        return f"{mean:.3f} ± {half:.3f}" if np.isfinite(half) else f"{mean:.3f}"

    table = [(low, o, m, *(fmt(s[low][o][m][st]) for st in STATS))
             for low in LOW_SIDES for o in OUTCOMES for m in METHODS]
    save_table(NAME, ["L side", "outcome", "method", "PoF", "frac", "worst rate", "gap", "r_H", "r_L",
                      "seeds in L", "mean seed degree", "seeds shared with total greedy"], table)
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write(f"\nNetwork: {stats['n']} blogs, {stats['m']} links, {stats['cross_share']:.3f} cross-side, "
                f"median degree {stats['median_degree']:.0f}, max {stats['max_degree']}\n\n")
        f.write("| side | blogs | mean degree | links within side | density within | cross links per blog |\n|---|---|---|---|---|---|\n")
        for side in ("liberal", "conservative"):
            d = stats[side]
            f.write(f"| {side} | {d['n']} | {d['mean_degree']:.1f} | {d['internal_edges']} | {d['density']:.4f} | {d['cross_per_node']:.2f} |\n")
        f.write("\n| L side | exposed share in L (mean) |\n|---|---|\n")
        for low in LOW_SIDES:
            sel = [r["exposed"]["L"] / sum(r["exposed"].values()) for r in rows if r["low"] == low]
            f.write(f"| {low} | {np.mean(sel):.3f} |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        data = json.loads((RESULTS / f"{NAME}.json").read_text())
        rows, stats = data["rows"], data["network"]
    else:
        stats = network_stats()
        tasks = [(low, d) for low in LOW_SIDES for d in range(args.draws)]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=CFG, mu_low=MU_LOW, k=K, methods=METHODS, network=stats, rows=rows))
    plot(rows, stats)


if __name__ == "__main__":
    main()
