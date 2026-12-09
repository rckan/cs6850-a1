"""Gap to optimal (roadmap goal 4): how far are the greedy methods from the best
seed set, now that rejection breaks submodularity?

On small graphs we enumerate every seed set of size k = 1..4 among all
non-rumor nodes, evaluate each once (saved and converted counts), and keep the
best value of three objectives under each outcome:
  total    total saved/converted                      (target of total greedy)
  maximin  (worst infected group's rate, total), lexicographic
                                                      (target of worst-first and soft-min greedy)
  parity   F_lambda = B/E - lambda * gap, lambda = 2  (target of DP greedy)
and, for roadmap goal 3's objectives:
  welfare0, welfare-3   metrics.welfare_score at alpha = 0 and -3 (target of welfare greedy):
                        groups with a positive rate first, then W_alpha over them
  dc       diversity constraints: (-shortfall, total), lexicographic, with each
           group's target its best rate from k_c = k n_c / n seeds inside itself.
           The optimum uses exact targets (from the same enumeration); DC greedy
           uses its own greedy targets, and is scored against the exact ones.
Each greedy method runs on the same worlds with the same candidates (every
non-rumor node), so the gap is purely optimization error, not sampling noise.

Graphs: Zachary's karate club (34 members, split by the club they joined;
"Officer" side is L) and 34-node two-group SBMs (24 H / 10 L, p_out/p_in = 0.2,
same mean degree as the club). Each draw is new rumor seeds, acceptance noise
and worlds (and a new SBM). p = 0.3 and 2 rumor seeds make the rumor reach
about 44% of nodes, close to the main network's 43%.

We also get the *true* price of fairness, best total over the total of the best
maximin set, to compare with the greedy-measured PoF used elsewhere.

Run:  python -m experiments.brute_force_small [--draws 10] [--processes 8]
      python -m experiments.brute_force_small --plot-only
"""

import argparse
import itertools
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG
from experiments.maximin_plotting import STYLE, save
from experiments.plotting import line_ci
from experiments.runner import mean_ci, run_tasks
from fairblock import graphs, metrics, seeding

NAME = "brute_force_small"
KS = [1, 2, 3, 4]
MU_LOW = 0.3
GRAPHS = ("Karate club", "SBM (34 nodes)")
CFG = dict(MAXIMIN_CONFIG, p=0.3, n_rumor=2, R_train=300, R_test=2, per_group=100,
           n_high=24, n_low=10, sbm_ratio=0.2, sbm_degree=78 * 2 / 34)
WELFARE_ALPHAS = {"welfare0": 0.0, "welfare-3": -3.0}
OBJECTIVES = ("total", "maximin", "parity", *WELFARE_ALPHAS, "dc")
GREEDY = {  # method -> objective it targets
    "Total greedy": "total",
    "Worst-first greedy": "maximin",
    "Soft-min greedy": "maximin",
    "DP greedy": "parity",
    "Welfare greedy (α=0)": "welfare0",
    "Welfare greedy (α=-3)": "welfare-3",
    "DC greedy": "dc",
}
IDX = {"saved": 0, "converted": 1}


def objective_values(counts, exposed, lam, targets=None):
    """Every objective for one seed set's counts under one outcome (dc only with targets)."""
    total = metrics.total_saved(counts)
    vals = dict(
        total=total,
        maximin=(metrics.min_rate(counts, exposed), total),
        parity=metrics.parity_objective(counts, exposed, lam),
        min_rate=metrics.min_rate(counts, exposed),
        **{name: metrics.welfare_score(counts, exposed, al) for name, al in WELFARE_ALPHAS.items()},
    )
    if targets is not None:
        vals["dc"] = metrics.dc_score(counts, exposed, targets)
        vals["shortfall"] = metrics.dc_shortfall(counts, exposed, targets)
    return vals


def exact_dc_targets(evals, groups, exposed, k, o):
    """Each infected group's best rate from k_c = k n_c / n seeds inside itself (exhaustive)."""
    labels, sizes = np.unique(np.asarray(groups), return_counts=True)
    shares = seeding.allocate(dict(zip(labels.tolist(), sizes.tolist())), k)
    targets = {}
    for g in metrics.infected(exposed):
        kg = shares.get(g, 0)
        best = 0.0
        if kg > 0:
            for S, counts in evals[kg].items():
                if all(groups[v] == g for v in S):
                    best = max(best, metrics.rates(counts[IDX[o]], exposed)[g])
        targets[g] = best
    return targets


def context(graph, draw):
    cfg = dict(CFG)
    if graph == "Karate club":
        return setup(MU_LOW, cfg, draw=draw, graph=graphs.karate_club())
    cfg["p_in"], cfg["p_out"] = graphs.sbm_probs(cfg["n_high"], cfg["n_low"], cfg["sbm_ratio"], cfg["sbm_degree"])
    return setup(MU_LOW, cfg, draw=draw)


def one_task(graph, draw):
    """Exhaustive optimum and every greedy method on one small instance."""
    ctx = context(graph, draw)
    ev, cands, exposed, lam = ctx["train"], ctx["candidates"], ctx["train"].exposed, CFG["lam"]

    # Every seed set's counts, then best[o][obj][k] = (value, seeds) plus the plain
    # min rate / total of each best set.
    evals = {k: {S: ev.evaluate(list(S)) for S in itertools.combinations(cands, k)} for k in KS}
    targets = {o: {k: exact_dc_targets(evals, ctx["groups"], exposed, k, o) for k in KS} for o in OUTCOMES}
    best = {o: {obj: {} for obj in OBJECTIVES} for o in OUTCOMES}
    for k in KS:
        for S, counts in evals[k].items():
            for o in OUTCOMES:
                vals = objective_values(counts[IDX[o]], exposed, lam, targets[o][k])
                for obj in OBJECTIVES:
                    cur = best[o][obj].get(k)
                    if cur is None or vals[obj] > cur["value"]:
                        best[o][obj][k] = dict(value=vals[obj], seeds=list(S), total=vals["total"], min_rate=vals["min_rate"],
                                               shortfall=vals["shortfall"])

    greedy = {o: {} for o in OUTCOMES}
    K = max(KS)
    for o in OUTCOMES:
        orders = {
            "Total greedy": seeding.greedy(ev, cands, K, lambda s, e: metrics.total_saved(s), o),
            "Worst-first greedy": seeding.worst_first_greedy(ev, cands, K, o, CFG["tol"], "total"),
            "Soft-min greedy": seeding.greedy(ev, cands, K, lambda s, e: metrics.soft_min_rate(s, e, CFG["tau"]), o),
            "DP greedy": seeding.greedy(ev, cands, K, lambda s, e: metrics.parity_objective(s, e, lam), o),
            "Welfare greedy (α=0)": seeding.greedy(ev, cands, K, lambda s, e: metrics.welfare_score(s, e, 0.0), o),
            "Welfare greedy (α=-3)": seeding.greedy(ev, cands, K, lambda s, e: metrics.welfare_score(s, e, -3.0), o),
        }
        for m, order in orders.items():
            greedy[o][m] = {}
            for k in KS:
                vals = objective_values(ev.evaluate(order[:k])[IDX[o]], exposed, lam, targets[o][k])
                greedy[o][m][k] = dict(value=vals[GREEDY[m]], seeds=order[:k], total=vals["total"], min_rate=vals["min_rate"],
                                       shortfall=vals["shortfall"])
        # DC targets depend on k, so DC greedy runs once per budget, not as a prefix.
        greedy[o]["DC greedy"] = {}
        for k in KS:
            seeds, _ = seeding.dc_greedy(ev, ctx["G"], ctx["groups"], cands, k, o)
            vals = objective_values(ev.evaluate(seeds)[IDX[o]], exposed, lam, targets[o][k])
            greedy[o]["DC greedy"][k] = dict(value=vals["dc"], seeds=seeds, total=vals["total"], min_rate=vals["min_rate"],
                                             shortfall=vals["shortfall"])

    # JSON keys must be strings.
    fix = lambda d: {o: {a: {str(k): v for k, v in b.items()} for a, b in d[o].items()} for o in d}
    return dict(graph=graph, draw=draw, exposed=exposed, S_N=ctx["S_N"], best=fix(best), greedy=fix(greedy))


def gap_stats(rows, graph, o, m, k):
    """Per-instance optimization gap of method m at budget k, plus whether it was exactly optimal."""
    obj = GREEDY[m]
    gaps, hit = [], []
    for r in rows:
        if r["graph"] != graph:
            continue
        g, b = r["greedy"][o][m][str(k)], r["best"][o][obj][str(k)]
        if obj == "total":
            gaps.append(g["total"] / b["total"] if b["total"] > 0 else 1.0)
            hit.append(g["total"] >= b["total"] - 1e-9)
        elif obj == "maximin":
            gaps.append(g["min_rate"] / b["min_rate"] if b["min_rate"] > 0 else 1.0)
            hit.append(g["min_rate"] >= b["min_rate"] - 1e-9)
        elif obj == "dc":  # total relative to the best feasible set; "optimal" = as good lexicographically
            gaps.append(g["total"] / b["total"] if b["total"] > 0 else 1.0)
            hit.append(g["shortfall"] <= b["shortfall"] + 1e-9 and g["total"] >= b["total"] - 1e-9)
        elif obj in WELFARE_ALPHAS:  # value = (groups with a positive rate, W over them)
            # W can be negative: shortfall OPT - greedy per exposed node, comparable only when
            # greedy reaches as many groups as the optimum (otherwise nan, and not a hit).
            E = sum(r["exposed"].values())
            same = g["value"][0] == b["value"][0]
            gaps.append((b["value"][1] - g["value"][1]) / E if same else float("nan"))
            hit.append(same and g["value"][1] >= b["value"][1] - 1e-9)
        else:  # parity objective can be negative, so report the shortfall OPT - greedy
            gaps.append(b["value"] - g["value"])
            hit.append(g["value"] >= b["value"] - 1e-9)
    return mean_ci(gaps), float(np.mean(hit))


def dc_feasible(rows, graph, o, k):
    """Share of instances where DC greedy meets every exact target (best sets always can)."""
    return float(np.mean([r["greedy"][o]["DC greedy"][str(k)]["shortfall"] <= 1e-9 for r in rows if r["graph"] == graph]))


def pof_stats(rows, graph, o, k):
    """True PoF (best total / total of the best maximin set) vs. the greedy-measured one."""
    true, measured = [], []
    for r in rows:
        if r["graph"] != graph:
            continue
        b = r["best"][o]
        true.append(b["total"][str(k)]["total"] / b["maximin"][str(k)]["total"])
        g = r["greedy"][o]
        measured.append(g["Total greedy"][str(k)]["total"] / g["Worst-first greedy"][str(k)]["total"])
    return mean_ci(true), mean_ci(measured)


PANELS = (("total", ("Total greedy",), "total / best"),
          ("maximin", ("Worst-first greedy", "Soft-min greedy"), "worst rate / best"),
          ("parity", ("DP greedy",), r"best $F_\lambda$ $-$ greedy $F_\lambda$"))
GRAPH_LINE = {"Karate club": "-", "SBM (34 nodes)": "--"}


def plot(rows):
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6), sharex=True, gridspec_kw=dict(wspace=0.38))
    for row, o in enumerate(OUTCOMES):
        for col, (obj, methods, ylabel) in enumerate(PANELS):
            ax = axes[row, col]
            for graph in GRAPHS:
                for m in methods:
                    stats = [gap_stats(rows, graph, o, m, k)[0] for k in KS]
                    style = dict(STYLE[m], linestyle=GRAPH_LINE[graph])
                    if graph != GRAPHS[0]:
                        style["markerfacecolor"] = "white"
                    line_ci(ax, KS, *zip(*stats), style, f"{m}, {graph}")
            ax.axhline(0 if obj == "parity" else 1, color="#52514e", linewidth=0.8, linestyle=":")
            ax.set_ylabel(f"{ylabel} ({o})")
            ax.set_xticks(KS)
    for ax in axes[1]:
        ax.set_xlabel("budget k")
    axes[0, 0].set_title("Total blocking")
    axes[0, 1].set_title("Maximin")
    axes[0, 2].set_title(r"Parity ($\lambda$ = 2)")
    handles, labels = [], []
    for ax in axes[0]:
        h, l = ax.get_legend_handles_labels()
        handles += h
        labels += l
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.09))
    n = len({r["draw"] for r in rows})
    fig.text(0.5, -0.01, f"Greedy vs. exhaustive optimum on the same worlds; {n} instances per graph; "
             "solid = karate club, dashed = SBM; bands = 95% CI", ha="center", fontsize=7, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        mean, half = c
        return f"{mean:.3f} ± {half:.3f}" if np.isfinite(half) else f"{mean:.3f}"

    table = []
    for graph in GRAPHS:
        for o in OUTCOMES:
            for m in GREEDY:
                for k in KS:
                    g, hit = gap_stats(rows, graph, o, m, k)
                    table.append((graph, o, m, k, fmt(g), f"{hit:.2f}"))
    save_table(NAME, ["graph", "outcome", "method", "k", "gap (ratio; parity: shortfall)", "share optimal"], table)
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write("\n| graph | outcome | k | true PoF (optimal sets) | PoF from greedy (total / worst-first) |\n|---|---|---|---|---|\n")
        for graph in GRAPHS:
            for o in OUTCOMES:
                for k in KS:
                    t, g = pof_stats(rows, graph, o, k)
                    f.write(f"| {graph} | {o} | {k} | {fmt(t)} | {fmt(g)} |\n")


EXTRA_PANELS = (("welfare0", "Welfare greedy (α=0)", r"(best $W$ $-$ greedy $W$) / E", r"Welfare, $\alpha$ = 0"),
                ("welfare-3", "Welfare greedy (α=-3)", r"(best $W$ $-$ greedy $W$) / E", r"Welfare, $\alpha$ = $-3$"),
                ("dc", "DC greedy", "total / best feasible", "Diversity constraints"))
EXTRA_STYLE = {"Welfare greedy (α=0)": dict(color="#2a9d8f", marker="o"),
               "Welfare greedy (α=-3)": dict(color="#0f4741", marker="o"),
               "DC greedy": dict(color="#eb6834", marker="s")}


def plot_extra(rows):
    """Second figure: gap to optimal for the goal-3 objectives (welfare and DC)."""
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6), sharex=True, gridspec_kw=dict(wspace=0.4))
    for row, o in enumerate(OUTCOMES):
        for col, (obj, m, ylabel, title) in enumerate(EXTRA_PANELS):
            ax = axes[row, col]
            for graph in GRAPHS:
                stats = [gap_stats(rows, graph, o, m, k)[0] for k in KS]
                style = dict(EXTRA_STYLE[m], linestyle=GRAPH_LINE[graph])
                if graph != GRAPHS[0]:
                    style["markerfacecolor"] = "white"
                line_ci(ax, KS, *zip(*stats), style, f"{m}, {graph}")
            ax.axhline(1 if obj == "dc" else 0, color="#52514e", linewidth=0.8, linestyle=":")
            ax.set_ylabel(f"{ylabel} ({o})")
            ax.set_xticks(KS)
            if row == 0:
                ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("budget k")
    handles, labels = [], []
    for ax in axes[0]:
        h, l = ax.get_legend_handles_labels()
        handles += h
        labels += l
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.09))
    n = len({r["draw"] for r in rows})
    fig.text(0.5, -0.01, f"Greedy vs. exhaustive optimum on the same worlds; {n} instances per graph; "
             "solid = karate club, dashed = SBM; bands = 95% CI", ha="center", fontsize=7, color="#52514e")
    save(fig, NAME + "_welfare_dc")
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write("\n| graph | outcome | k | DC greedy meets every exact target | true PoF of DC (best total / best DC total) |\n|---|---|---|---|---|\n")
        for graph in GRAPHS:
            for o in OUTCOMES:
                for k in KS:
                    pofs = [r["best"][o]["total"][str(k)]["total"] / r["best"][o]["dc"][str(k)]["total"] for r in rows if r["graph"] == graph]
                    mean, half = mean_ci(pofs)
                    f.write(f"| {graph} | {o} | {k} | {dc_feasible(rows, graph, o, k):.2f} | {mean:.3f} ± {half:.3f} |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        tasks = [(g, d) for g in GRAPHS for d in range(args.draws)]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=CFG, ks=KS, mu_low=MU_LOW, rows=rows))
    plot(rows)
    plot_extra(rows)


if __name__ == "__main__":
    main()
