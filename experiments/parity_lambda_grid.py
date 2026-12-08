"""Parity lambda sweep at several mu_L and k, over many draws (roadmap goal 1).

Extends Experiment C (parity_pareto.py: one network, mu_L = 0.3, k = 10) to a
grid of mu_L and budgets, with means and 95% CIs over independent draws. For
each (mu_L, lambda, draw), DP greedy runs once to max(KS) and every budget is
read off by prefix, as in the other experiments. Total greedy and worst-first
(maximin) greedy are the references, so each lambda can be compared with
maximin on the same draw: does any lambda reach maximin's worst-group rate at
lower cost?

The question the sweep answers: does the converted cost of parity depend on
the acceptance gap (mu_L) and the budget, and where in lambda does DP greedy
switch from "total greedy" to "all seeds in L"? (On the exploratory network
the switch is near w_H, about 0.8, where H's rate turns into a negative
weight in F_lambda.)

Run:  python -m experiments.parity_lambda_grid [--draws 20] [--processes 8]
      python -m experiments.parity_lambda_grid --plot-only
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, seed_sets
from experiments.maximin_plotting import STYLE, save
from experiments.runner import mean_ci, run_tasks
from experiments.sweep_homophily import gap

NAME = "parity_lambda_grid"
MU_LOWS = [0.3, 0.5, 0.7]
KS = [5, 10, 20]
LAMBDAS = [0.0, 0.5, 0.7, 0.8, 0.9, 1.0, 2.0, 8.0]
REFS = ("Total greedy", "Worst-first greedy")
K_COLORS = {5: "#f2a27e", 10: "#eb6834", 20: "#8f3510"}  # light to dark: one hue (DP greedy's), budget as lightness
STATS = ("pof", "frac", "min_rate", "d_worst", "gap", "r_H", "r_L", "n_low")


def summarize_seeds(ctx, seeds, outcome):
    r = measure(ctx["test"], seeds, outcome)
    return dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"], gap=gap(r["rates"], ctx["test"].exposed),
                n_low=int((ctx["groups"][seeds] == "L").sum()), seeds=list(seeds))


def one_task(mu_low, draw, lam):
    """lam=None runs the reference methods; otherwise DP greedy with that lambda. Runs in a worker."""
    cfg = dict(MAXIMIN_CONFIG) if lam is None else dict(MAXIMIN_CONFIG, lam=lam)
    ctx = setup(mu_low, cfg, draw=draw)
    methods = REFS if lam is None else ("DP greedy",)
    out = dict(mu_low=mu_low, draw=draw, lam=lam, exposed=ctx["test"].exposed, results={})
    for o in OUTCOMES:
        sets = seed_sets(ctx, KS, o, methods, cfg)
        out["results"][o] = {m: {str(k): summarize_seeds(ctx, sets[m][k], o) for k in KS} for m in methods}
    return out


def summarize(rows):
    """{(outcome, mu_L, k, key): {stat: (mean, half)}}, key = lambda or a reference method name.

    PoF and d_worst are paired within a draw: total greedy's total over the
    method's, and the method's worst-group rate minus worst-first's.
    """
    refs = {(r["mu_low"], r["draw"]): r for r in rows if r["lam"] is None}
    out = {}
    for o in OUTCOMES:
        for mu in MU_LOWS:
            for k in KS:
                for key in (*REFS, *LAMBDAS):
                    vals = {s: [] for s in STATS}
                    for row in rows:
                        if row["mu_low"] != mu:
                            continue
                        if isinstance(key, str):
                            if row["lam"] is not None:
                                continue
                            r = row["results"][o][key][str(k)]
                        else:
                            if row["lam"] != key:
                                continue
                            r = row["results"][o]["DP greedy"][str(k)]
                        ref = refs[(mu, row["draw"])]["results"][o]
                        best, wf = ref["Total greedy"][str(k)], ref["Worst-first greedy"][str(k)]
                        vals["pof"].append(best["frac"] / r["frac"] if r["frac"] > 0 else np.nan)
                        vals["d_worst"].append(r["min_rate"] - wf["min_rate"])
                        vals["r_H"].append(r["rates"]["H"])
                        vals["r_L"].append(r["rates"]["L"] if row["exposed"]["L"] > 0 else np.nan)
                        for s in ("frac", "min_rate", "gap", "n_low"):
                            vals[s].append(r[s])
                    out[(o, mu, k, key)] = {s: mean_ci(v) for s, v in vals.items()}
    return out


def plot(rows):
    summ = summarize(rows)
    n_draws = len({r["draw"] for r in rows})
    fig, axes = plt.subplots(2, len(MU_LOWS), figsize=(7.6, 4.8), gridspec_kw=dict(wspace=0.3, hspace=0.45))
    for i, o in enumerate(OUTCOMES):
        for j, mu in enumerate(MU_LOWS):
            ax = axes[i, j]
            for k in KS:
                pts = [summ[(o, mu, k, lam)] for lam in LAMBDAS]
                xs, ys = [p["gap"][0] for p in pts], [p["frac"][0] for p in pts]
                ax.plot(xs, ys, color=K_COLORS[k], marker=STYLE["DP greedy"]["marker"], markersize=3, linewidth=1)
                ax.annotate("λ=0", (xs[0], ys[0]), xytext=(3, 2), textcoords="offset points", fontsize=5.5, color=K_COLORS[k])
                ax.annotate(f"λ={LAMBDAS[-1]:g}", (xs[-1], ys[-1]), xytext=(3, -6), textcoords="offset points",
                            fontsize=5.5, color=K_COLORS[k])
                for m, mk in (("Total greedy", "o"), ("Worst-first greedy", "D")):
                    s = summ[(o, mu, k, m)]
                    ax.plot(s["gap"][0], s["frac"][0], linestyle="none", marker=mk, markersize=5,
                            markerfacecolor="white", markeredgecolor=K_COLORS[k], markeredgewidth=1.2)
            ax.set_title(rf"{o.capitalize()}, $\mu_L$={mu:g}")
            ax.set_xlabel(f"gap ({o} rate)")
            if j == 0:
                ax.set_ylabel(f"fraction of exposed {o}")
    handles = [plt.Line2D([], [], color=K_COLORS[k], linewidth=2, label=f"k={k}") for k in KS]
    handles += [
        plt.Line2D([], [], color="#52514e", marker=STYLE["DP greedy"]["marker"], markersize=3, linewidth=1, label="DP greedy (λ from 0 to 8)"),
        plt.Line2D([], [], color="#52514e", marker="o", markerfacecolor="white", linestyle="none", label="Total greedy"),
        plt.Line2D([], [], color="#52514e", marker="D", markerfacecolor="white", linestyle="none", label="Worst-first greedy"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=6.5)
    fig.text(0.5, -0.01, f"λ ∈ {{{', '.join(f'{l:g}' for l in LAMBDAS)}}}, joined in λ order; means over {n_draws} draws "
             "(CIs in the table)", ha="center", fontsize=7, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        mean, half = c
        return f"{mean:.3f} ± {half:.3f}" if np.isfinite(half) else f"{mean:.3f}"

    table = []
    for o in OUTCOMES:
        for mu in MU_LOWS:
            for k in KS:
                for key in (*REFS, *LAMBDAS):
                    label = key if isinstance(key, str) else f"DP greedy λ={key:g}"
                    table.append((o, mu, k, label, *(fmt(summ[(o, mu, k, key)][s]) for s in STATS)))
    save_table(NAME, ["outcome", "mu_L", "k", "method", "PoF", "frac", "worst rate", "worst − worst-first's",
                      "gap", "r_H", "r_L", "seeds in L"], table)
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write(f"\nMeans ± 95% CI over {n_draws} draws. PoF = total greedy's total / method's (same draw). "
                "\"worst − worst-first's\" > 0 means the method's worst-group rate beats maximin's on the same draw.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        tasks = [(mu, d, lam) for mu in MU_LOWS for d in range(args.draws) for lam in (None, *LAMBDAS)]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=MAXIMIN_CONFIG, mu_lows=MU_LOWS, ks=KS, lambdas=LAMBDAS, rows=rows))
    plot(rows)


if __name__ == "__main__":
    main()
