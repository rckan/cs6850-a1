"""Experiment C: sweep the parity weight lambda (total blocked vs DP gap front).

DP greedy maximizes B/E - lambda * dp_gap at fixed k; each lambda gives one
point. The grid is dense around w_H (about 0.81), where H's rate changes from a
positive to a negative weight in the objective. Points are not joined: sampling
noise means they are not ordered by lambda. Other methods are single reference
points.

Run:  python -m experiments.parity_pareto            (exploratory network, k=10, mu_L=0.3)
      python -m experiments.parity_pareto --draws 20 (the same lambda grid and setting,
            means and 95% CIs over 20 networks; writes parity_pareto_multidraw)

The lambda sweep at other mu_L and k is parity_lambda_grid.py.
"""

import json

import matplotlib.pyplot as plt

from experiments.common import CONFIG, METHODS, OUTCOMES, RESULTS, measure, save_json, save_table, seed_sets, setup
from experiments.plotting import MUTED, STYLE, save
from experiments.runner import aggregate, cli, fmt_ci, run_tasks

LAMBDAS = [0.0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.5, 2.0, 4.0, 8.0]
LABELED = {0.0, 0.5, 0.6, 0.7, 0.85, 1.0, 2.0, 8.0}  # the rest are plotted but unlabeled, to keep labels legible
MU_LOW = 0.3
K = 10


def main():
    ctx = setup(MU_LOW)
    results = {}
    for o in OUTCOMES:
        front = []
        for lam in LAMBDAS:
            seeds = seed_sets(ctx, [K], o, methods=["DP greedy"], cfg={**CONFIG, "lam": lam})["DP greedy"][K]
            front.append(dict(lam=lam, seeds=seeds, n_low=int((ctx["groups"][seeds] == "L").sum()), **measure(ctx["test"], seeds, o)))
        refs = seed_sets(ctx, [K], o, methods=[m for m in METHODS if m != "DP greedy"])
        results[o] = dict(front=front, refs={m: measure(ctx["test"], s[K], o) for m, s in refs.items()})
        print(f"{o} done", flush=True)
    save_json("parity_pareto", dict(config=CONFIG, mu_low=MU_LOW, k=K, results=results))
    plot(results)


def merged_labels(front, tol=0.05):
    """One label per cluster of nearly identical points (within tol of each axis range)."""
    xs, ys = [r["dp_gap"] for r in front], [r["frac"] for r in front]
    dx, dy = (max(xs) - min(xs)) or 1, (max(ys) - min(ys)) or 1
    clusters = []
    for r in front:
        for c in clusters:
            if abs(r["dp_gap"] - c[0]["dp_gap"]) < tol * dx and abs(r["frac"] - c[0]["frac"]) < tol * dy:
                c.append(r)
                break
        else:
            clusters.append([r])
    return [(c[0]["dp_gap"], c[0]["frac"], "λ=" + ",".join(f"{r['lam']:g}" for r in c)) for c in clusters]


def plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw=dict(wspace=0.35))
    for ax, o in zip(axes, OUTCOMES):
        front = results[o]["front"]
        ax.plot([r["dp_gap"] for r in front], [r["frac"] for r in front], linestyle="none",
                label="DP greedy (one point per λ)", **STYLE["DP greedy"])
        offsets = [(4, -8), (4, 3), (-24, 3)]
        for i, (x, y, text) in enumerate(merged_labels([r for r in front if r["lam"] in LABELED])):
            ax.annotate(text, (x, y), xytext=offsets[i % 3], textcoords="offset points", fontsize=6)
        for m, r in results[o]["refs"].items():
            ax.plot(r["dp_gap"], r["frac"], linestyle="none", label=m, **STYLE[m])
        ax.set_xlabel(f"DP gap ({o} rate)")
        ax.set_ylabel(f"fraction of exposed {o}")
        ax.set_title(rf"{o.capitalize()}: k={K}, $\mu_L$={MU_LOW}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "parity_pareto")

    rows = [(o, f"DP greedy λ={r['lam']:g}", r["n_low"], r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"]) for o in OUTCOMES for r in results[o]["front"]]
    rows += [(o, m, "", r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"]) for o in OUTCOMES for m, r in results[o]["refs"].items()]
    save_table("parity_pareto", ["outcome", "method", "seeds in L", "frac", "dp_gap", "r_H", "r_L"], rows)


def run_cell(draw):
    """Every lambda plus the reference methods at k=K, mu_L=MU_LOW on one network.

    Results are keyed by outcome, then str(K), the layout compare_multidraw reads.
    """
    ctx = setup(MU_LOW, draw=draw)
    out = dict(mu_low=MU_LOW, draw=draw, results={})
    for o in OUTCOMES:
        front = []
        for lam in LAMBDAS:
            s = seed_sets(ctx, [K], o, methods=["DP greedy"], cfg={**CONFIG, "lam": lam})["DP greedy"][K]
            front.append(dict(lam=lam, n_low=int((ctx["groups"][s] == "L").sum()), **measure(ctx["test"], s, o)))
        refs = seed_sets(ctx, [K], o, methods=[m for m in METHODS if m != "DP greedy"])
        out["results"][o] = {str(K): dict(front=front, refs={m: measure(ctx["test"], sets[K], o) for m, sets in refs.items()})}
    return out


def plot_multi(rows):
    rows = [r for r in rows if r["mu_low"] == MU_LOW]  # older result files also hold other mu_L
    agg = aggregate([r["results"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw=dict(wspace=0.35))
    for ax, o in zip(axes, OUTCOMES):
        cell = agg[o][str(K)]
        xs, ys = [r["dp_gap"] for r in cell["front"]], [r["frac"] for r in cell["front"]]
        ax.errorbar([x[0] for x in xs], [y[0] for y in ys], xerr=[x[1] for x in xs], yerr=[y[1] for y in ys],
                    linestyle="none", elinewidth=0.6, label="DP greedy (one point per λ)", **STYLE["DP greedy"])
        pts = [dict(lam=lam, dp_gap=x[0], frac=y[0]) for lam, x, y in zip(LAMBDAS, xs, ys) if lam in LABELED]
        for n, (x, y, text) in enumerate(merged_labels(pts)):
            ax.annotate(text, (x, y), xytext=[(4, -8), (4, 3), (-24, 3)][n % 3], textcoords="offset points", fontsize=6)
        for m, r in cell["refs"].items():
            ax.errorbar(r["dp_gap"][0], r["frac"][0], xerr=r["dp_gap"][1], yerr=r["frac"][1],
                        linestyle="none", elinewidth=0.6, label=m, **STYLE[m])
        ax.set_xlabel(f"DP gap ({o} rate)")
        ax.set_ylabel(f"fraction of exposed {o}")
        ax.set_title(rf"{o.capitalize()}: k={K}, $\mu_L$={MU_LOW}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.text(0.5, -0.04, f"{len(rows)} networks, bars = 95% CI", ha="center", va="top", fontsize=7, color=MUTED)
    save(fig, "parity_pareto_multidraw")

    table = []
    for o in OUTCOMES:
        cell = agg[o][str(K)]
        for lam, r in zip(LAMBDAS, cell["front"]):
            table.append((o, f"DP greedy λ={lam:g}", *(fmt_ci(x) for x in (r["n_low"], r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"]))))
        for m, r in cell["refs"].items():
            table.append((o, m, "", *(fmt_ci(x) for x in (r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"]))))
    save_table("parity_pareto_multidraw", ["outcome", "method", "seeds in L", "frac", "dp_gap", "r_H", "r_L"], table)


if __name__ == "__main__":
    args = cli()
    if args.draws == 1:
        if args.plot_only:
            plot(json.loads((RESULTS / "parity_pareto.json").read_text())["results"])
        else:
            main()
    else:
        name = "parity_pareto_multidraw"
        if args.plot_only:
            rows = json.loads((RESULTS / f"{name}.json").read_text())["rows"]
        else:
            rows = run_tasks(run_cell, [(d,) for d in range(args.draws)], processes=args.processes)
            save_json(name, dict(config=CONFIG, lambdas=LAMBDAS, mu_low=MU_LOW, k=K, rows=rows))
        plot_multi(rows)
