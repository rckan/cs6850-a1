"""Experiment A: sweep the low group's mean acceptance mu_L at a fixed budget k.

Plots total blocked fraction and DP gap against mu_L for each method, under both
outcome definitions, and compares the measured price of fairness with the
ceiling-model formula PoF = w_H + r w_L (r = realized mean a_H / mean a_L,
w_g = exposure share).

Run:  python -m experiments.parity_sweep_acceptance            (exploratory network)
      python -m experiments.parity_sweep_acceptance --draws 20 (means and 95% CIs over
            20 networks; writes parity_sweep_acceptance_multidraw and parity_pof_multidraw)
"""

import json

import matplotlib.pyplot as plt

from experiments.common import CONFIG, METHODS, OUTCOMES, RESULTS, measure, save_json, save_table, seed_sets, setup
from experiments.plotting import STYLE, line, line_cells, save
from experiments.runner import aggregate, cli, fmt_ci, run_tasks

MU_LOW = [0.8, 0.6, 0.45, 0.3, 0.15]  # mu_H = 0.8: first point is equal means
K = 10


def run(draw=0, progress=True):
    results = {o: {m: [] for m in METHODS} for o in OUTCOMES}
    pof = {o: [] for o in OUTCOMES}
    for mu_low in MU_LOW:
        ctx = setup(mu_low, draw=draw)
        for o in OUTCOMES:
            seeds = seed_sets(ctx, [K], o)
            for m in METHODS:
                s = seeds[m][K]
                n_low = int((ctx["groups"][s] == "L").sum())
                results[o][m].append(dict(mu_low=mu_low, a_mean=ctx["a_mean"], seeds=s, n_low=n_low, **measure(ctx["test"], s, o)))
            e = ctx["test"].exposed
            w_h, w_l = e["H"] / sum(e.values()), e["L"] / sum(e.values())
            best = results[o]["Total greedy"][-1]["frac"]
            pof[o].append(dict(
                mu_low=mu_low,
                formula=w_h + (ctx["a_mean"]["H"] / ctx["a_mean"]["L"]) * w_l,
                dp=best / results[o]["DP greedy"][-1]["frac"],
                analytic=best / results[o]["Analytic E/a"][-1]["frac"],
            ))
        if progress:
            print(f"mu_L={mu_low} done", flush=True)
    return dict(results=results, pof=pof)


def main():
    out = run()
    save_json("parity_sweep_acceptance", dict(config=CONFIG, k=K, **out))
    plot(out["results"], out["pof"])


def run_draw(draw):
    return run(draw, progress=False)


def plot_multi(agg, n_draws):
    results, pof = agg["results"], agg["pof"]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            line_cells(axes[row, 0], MU_LOW, [r["frac"] for r in results[o][m]], STYLE[m], m)
            line_cells(axes[row, 1], MU_LOW, [r["dp_gap"] for r in results[o][m]], STYLE[m], m)
        axes[row, 0].set_ylabel(f"fraction of exposed {o}")
        axes[row, 1].set_ylabel(f"DP gap ({o} rate)")
    for ax in axes[1]:
        ax.set_xlabel(r"mean acceptance of low group $\mu_L$ ($\mu_H$ = 0.8)")
    axes[0, 0].set_title(f"Total blocked, k={K}")
    axes[0, 1].set_title("DP gap (max minus min group rate)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.01, f"{n_draws} networks, bands = 95% CI", ha="center", fontsize=7, color="#52514e")
    save(fig, "parity_sweep_acceptance_multidraw")

    rows = [(o, m, mu, *(fmt_ci(x) for x in (r["n_low"], r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"])))
            for o in OUTCOMES for m in METHODS for mu, r in zip(MU_LOW, results[o][m])]
    save_table("parity_sweep_acceptance_multidraw", ["outcome", "method", "mu_L", "seeds in L", "frac", "dp_gap", "r_H", "r_L"], rows)
    rows = [(o, mu, fmt_ci(p["formula"]), fmt_ci(p["dp"]), fmt_ci(p["analytic"])) for o in OUTCOMES for mu, p in zip(MU_LOW, pof[o])]
    save_table("parity_pof_multidraw", ["outcome", "mu_L", "PoF formula", "PoF DP", "PoF analytic"], rows)


def plot(results, pof):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            line(axes[row, 0], MU_LOW, [r["frac"] for r in results[o][m]], m)
            line(axes[row, 1], MU_LOW, [r["dp_gap"] for r in results[o][m]], m)
        axes[row, 0].set_ylabel(f"fraction of exposed {o}")
        axes[row, 1].set_ylabel(f"DP gap ({o} rate)")
    for ax in axes[1]:
        ax.set_xlabel(r"mean acceptance of low group $\mu_L$ ($\mu_H$ = 0.8)")
    axes[0, 0].set_title(f"Total blocked, k={K}")
    axes[0, 1].set_title("DP gap (max minus min group rate)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    save(fig, "parity_sweep_acceptance")

    rows = [(o, m, r["mu_low"], r["n_low"], r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"])
            for o in OUTCOMES for m in METHODS for r in results[o][m]]
    save_table("parity_sweep_acceptance", ["outcome", "method", "mu_L", "seeds in L", "frac", "dp_gap", "r_H", "r_L"], rows)
    rows = [(o, p["mu_low"], p["formula"], p["dp"], p["analytic"]) for o in OUTCOMES for p in pof[o]]
    save_table("parity_pof", ["outcome", "mu_L", "PoF formula", "PoF DP", "PoF analytic"], rows)


if __name__ == "__main__":
    args = cli()
    if args.draws == 1:
        if args.plot_only:
            data = json.loads((RESULTS / "parity_sweep_acceptance.json").read_text())
            plot(data["results"], data["pof"])
        else:
            main()
    else:
        name = "parity_sweep_acceptance_multidraw"
        if args.plot_only:
            rows = json.loads((RESULTS / f"{name}.json").read_text())["rows"]
        else:
            rows = run_tasks(run_draw, [(d,) for d in range(args.draws)], processes=args.processes)
            save_json(name, dict(config=CONFIG, k=K, mu_low=MU_LOW, rows=rows))
        plot_multi(aggregate(rows), len(rows))
