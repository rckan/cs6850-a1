"""Why does shielding fail on Political Blogs? Synthetic look-alikes (roadmap goal 1).

Hypothesis: shielding works on the base SBM because a rumor cannot keep spreading
inside L on its own (L's within-group branching factor R_L = p E[k(k-1)]/E[k]
is about 0.6 < 1), so L's exposure is imported from H and seeds in H cut it off.
On Political Blogs R_L is about 3.5, so the rumor spreads inside L and only L
nodes that accept the truth can stop it.

Two experiments, both at mu_L = 0.3, k = 10, with total greedy, strict DP,
worst-first and soft-min greedy:

  ladder   step from the base SBM to Political Blogs, changing one thing at a time:
             sbm_base     the exploratory SBM (350/150, p_out/p_in = 0.2, p = 0.08)
             equal_groups 250/250, same p_out/p_in, mean degree and p
             blogs_sbm    Political Blogs' group sizes and block edge counts, Poisson
                          degrees, p = 0.05 (the IC probability used on the blogs)
             blogs_dcsbm  degree-corrected SBM fitted to the blogs (each blog keeps its
                          expected within- and cross-group degree)
             blogs_rewired the blogs with random swaps that keep every node's within-
                          and cross-group degree (removes higher-order structure)
             polblogs     the real network (L = conservative)
  r_sweep  the base SBM with only L's internal edge probability changed, so that
           R_L runs from 0.25 to 3 (H, the cross edges and p stay fixed)

Every (setting, draw) pair is a new network (except polblogs), rumor seeds,
acceptance noise and set of worlds. Besides the methods, each task records
R_H, R_L and the "shieldable share": L's saved rate when every non-rumor node of
H is a truth seed, i.e. the part of L's exposure that blocking in H can remove.

Run:  python -m experiments.shielding_ladder ladder [--draws 20] [--processes 8]
      python -m experiments.shielding_ladder r_sweep --draws 20
      python -m experiments.shielding_ladder all --plot-only
Writes results/shielding_{ladder,r_sweep}.json and figures/shielding_{ladder,r_sweep}.{png,pdf,md}.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, draw_seeds, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, seed_sets
from experiments.maximin_plotting import MUTED, STYLE, save
from experiments.plotting import line_ci
from experiments.runner import fmt_ci, mean_ci, run_tasks
from experiments.sweep_homophily import FAIR, METHODS, gap, mean_degree
from fairblock import graphs

MU_LOW = 0.3
K = 10
BASE = MAXIMIN_CONFIG
BLOGS_P = 0.05
RUNGS = {  # key -> tick label
    "sbm_base": "Base SBM\n350/150",
    "equal_groups": "Equal\ngroups",
    "blogs_sbm": "Blogs-sized\nSBM",
    "blogs_dcsbm": "Degree-\ncorrected",
    "blogs_rewired": "Rewired\nblogs",
    "polblogs": "Political\nBlogs",
}
TICKS = {  # short tick labels, so the six rungs fit under one panel
    "sbm_base": "Base\nSBM",
    "equal_groups": "Equal\ngroups",
    "blogs_sbm": "Blogs-\nsized",
    "blogs_dcsbm": "Deg.\ncorr.",
    "blogs_rewired": "Rewired\nblogs",
    "polblogs": "Pol.\nBlogs",
}
R_TARGETS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
NAMES = {"ladder": "shielding_ladder", "r_sweep": "shielding_r_sweep"}


def network(kind, x, draw):
    """(graph or None, cfg) for one setting. graph=None means setup's own base SBM."""
    seed = draw_seeds(BASE, draw)["graph_seed"]
    n_high, n_low = BASE["n_high"], BASE["n_low"]
    if kind == "r_sweep":
        p_ll = x / (BASE["p"] * (n_low - 1))  # Poisson within-degree: R = p * mean degree
        return graphs.block_sbm(n_high, n_low, BASE["p_in"], p_ll, BASE["p_out"], seed=seed), BASE
    if x == "sbm_base":
        return None, BASE
    if x == "equal_groups":
        half = (n_high + n_low) // 2
        return graphs.sbm_fixed_degree(half, half, BASE["p_out"] / BASE["p_in"], mean_degree(BASE), seed=seed), BASE
    blogs = graphs.load_polblogs(low="conservative")
    cfg = dict(BASE, p=BLOGS_P)
    make = {"blogs_sbm": graphs.block_matched_sbm, "blogs_dcsbm": graphs.degree_corrected_sbm,
            "blogs_rewired": graphs.rewire_within_blocks}.get(x)
    if make is None:
        if x != "polblogs":
            raise ValueError(x)
        return blogs, cfg
    return make(*blogs, seed=seed), cfg


def one_task(kind, x, draw):
    """Every method under both outcomes on one network, plus structure. Runs in a worker."""
    graph, cfg = network(kind, x, draw)
    ctx = setup(MU_LOW, cfg, draw=draw, graph=graph)
    G, groups, exposed = ctx["G"], ctx["groups"], ctx["test"].exposed
    h_seeds = [v for v in np.flatnonzero(groups == "H").tolist() if v not in set(ctx["S_N"])]
    _, cross = graphs.group_degrees(G, groups)
    out = dict(kind=kind, x=x, draw=draw, exposed=exposed,
               structure=dict(n=G.number_of_nodes(), mean_degree=2 * G.number_of_edges() / G.number_of_nodes(),
                              cross_share=float(cross.sum() / 2 / G.number_of_edges()),
                              max_degree=max(d for _, d in G.degree()),
                              **{f"R_{g}": r for g, r in graphs.within_group_r(G, groups, cfg["p"]).items()},
                              shieldable=measure(ctx["test"], h_seeds, "saved")["rates"]["L"],
                              exposed_share=sum(exposed.values()) / G.number_of_nodes(),
                              w_L=exposed["L"] / sum(exposed.values())),
               results={})
    for o in OUTCOMES:
        seeds = seed_sets(ctx, [K], o, METHODS, cfg)
        res = {}
        for m in METHODS:
            s = seeds[m][K]
            r = measure(ctx["test"], s, o)
            res[m] = dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"], gap=gap(r["rates"], exposed),
                          n_low=int((groups[s] == "L").sum()), seeds=s)
        out["results"][o] = res
    return out


STATS = ("pof", "frac", "min_rate", "gap", "r_H", "r_L", "n_low")
STRUCT = ("R_L", "R_H", "shieldable", "exposed_share", "w_L", "mean_degree", "cross_share", "max_degree")


def summarize(rows, values):
    """{outcome: {method: {stat: [(mean, half) per value]}}}, {stat: [(mean, half) per value]}."""
    summary = {o: {m: {st: [] for st in STATS} for m in METHODS} for o in OUTCOMES}
    struct = {st: [] for st in STRUCT}
    for x in values:
        sel = [r for r in rows if r["x"] == x]
        for st in STRUCT:
            struct[st].append(mean_ci([r["structure"][st] for r in sel]))
        for o in OUTCOMES:
            for m in METHODS:
                vals = {st: [] for st in STATS}
                for row in sel:
                    r, best = row["results"][o][m], row["results"][o]["Total greedy"]["frac"]
                    vals["pof"].append(best / r["frac"] if r["frac"] > 0 else np.nan)
                    vals["r_H"].append(r["rates"]["H"])
                    vals["r_L"].append(r["rates"]["L"])
                    for st in ("frac", "min_rate", "gap", "n_low"):
                        vals[st].append(r[st])
                for st in STATS:
                    summary[o][m][st].append(mean_ci(vals[st]))
    return summary, struct


def plot(kind, rows):
    values = list(RUNGS) if kind == "ladder" else R_TARGETS
    summary, struct = summarize(rows, values)
    xs = np.arange(len(values)) if kind == "ladder" else np.array(values)
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.8), sharex=True, gridspec_kw=dict(wspace=0.38))
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            s = summary[o][m]
            if m in FAIR:
                line_ci(axes[row, 0], xs, *zip(*s["pof"]), STYLE[m], m)
            line_ci(axes[row, 1], xs, *zip(*s["r_L"]), STYLE[m], m)
            line_ci(axes[row, 2], xs, *zip(*s["n_low"]), STYLE[m], m)
        axes[row, 0].axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
        axes[row, 0].set_ylabel(f"price of fairness ({o})")
        axes[row, 1].set_ylabel(f"L's {o} rate")
        axes[row, 2].set_ylabel("seeds in L")
    mean, half = zip(*struct["shieldable"])
    line_ci(axes[0, 1], xs, mean, half, dict(color="#222222", linestyle="--", marker=None), "L saved if all of H blocked")
    axes[0, 1].legend(loc="lower left", fontsize=6, frameon=False, handles=axes[0, 1].get_lines()[-1:])
    if kind == "ladder":
        labels = [f"{TICKS[v]}\n{struct['R_L'][i][0]:.2f}" for i, v in enumerate(values)]
        for ax in axes[1]:
            ax.set_xticks(xs, labels, fontsize=5.5)
    else:
        for ax in axes[:, :].ravel():
            ax.axvline(1, color=MUTED, linewidth=0.6, linestyle="--")
        for ax in axes[1]:
            ax.set_xticks(xs, [f"{v:g}" for v in values])
            ax.set_xlabel(r"L's within-group branching factor $R_L$")
    n_draws = len({r["draw"] for r in rows})
    axes[0, 0].set_title("Price of fairness (vs. total greedy)")
    axes[0, 1].set_title("Low group's rate")
    axes[0, 2].set_title(f"Seeds in L (of {K})")
    handles, labels_ = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=len(METHODS), frameon=False, bbox_to_anchor=(0.5, 1.03))
    note = "number under each step: $R_L$; " if kind == "ladder" else "dashed line: $R_L$ = 1; base SBM is $R_L\\approx0.6$; "
    fig.text(0.5, -0.02, rf"$\mu_L$={MU_LOW}, k={K}; {note}{n_draws} draws, bands = 95% CI", ha="center", fontsize=7, color=MUTED)
    name = NAMES[kind]
    save(fig, name)

    label = (lambda v: RUNGS[v].replace("\n", " ")) if kind == "ladder" else (lambda v: f"{v:g}")
    cols = ("pof", "frac", "min_rate", "gap", "r_H", "r_L", "n_low")
    table = [(o, m, label(x), *(fmt_ci(summary[o][m][st][i]) for st in cols))
             for o in OUTCOMES for m in METHODS for i, x in enumerate(values)]
    save_table(name, ["outcome", "method", "setting", "PoF", "frac", "worst rate", "gap", "r_H", "r_L", "seeds in L"], table)
    with open(FIGURES / f"{name}.md", "a") as f:
        f.write("\n| setting | " + " | ".join(STRUCT) + " |\n|" + "---|" * (len(STRUCT) + 1) + "\n")
        for i, x in enumerate(values):
            f.write(f"| {label(x)} | " + " | ".join(fmt_ci(struct[st][i], 3 if st not in ("mean_degree", "max_degree") else 1)
                                                   for st in STRUCT) + " |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=[*NAMES, "all"])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    for kind in (NAMES if args.kind == "all" else [args.kind]):
        name = NAMES[kind]
        values = list(RUNGS) if kind == "ladder" else R_TARGETS
        if args.plot_only:
            rows = json.loads((RESULTS / f"{name}.json").read_text())["rows"]
        else:
            print(f"--- {name}", flush=True)
            rows = run_tasks(one_task, [(kind, x, d) for x in values for d in range(args.draws)], processes=args.processes)
            save_json(name, dict(config=BASE, blogs_p=BLOGS_P, values=values, mu_low=MU_LOW, k=K, methods=METHODS, rows=rows))
        plot(kind, rows)


if __name__ == "__main__":
    main()
