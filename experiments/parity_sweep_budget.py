"""Experiment B: sweep the budget k at fixed mu_L (tests Claim 2, leveling down).

Ceiling model prediction: once the low group's converted rate saturates near
its mean acceptance, DP greedy's total stops rising. The ceiling only holds for
the converted rate; the saved rate shows shielding. Right panels compare DP
greedy's per-group rates with total greedy's.

Run:  python -m experiments.parity_sweep_budget            (exploratory network)
      python -m experiments.parity_sweep_budget --draws 20 (means and 95% CIs over 20
            networks; writes parity_sweep_budget_multidraw)
"""

import json

import matplotlib.pyplot as plt

from experiments.common import CONFIG, METHODS, OUTCOMES, RESULTS, measure, save_json, save_table, seed_sets, setup
from experiments.plotting import MUTED, STYLE, line, line_cells, save
from experiments.runner import aggregate, cli, fmt_ci, run_tasks

MU_LOW = 0.3
KS = list(range(1, 31))


def run(draw=0, progress=True):
    ctx = setup(MU_LOW, draw=draw)
    results = {}
    for o in OUTCOMES:
        seeds = seed_sets(ctx, KS, o)
        results[o] = {m: [dict(k=k, **measure(ctx["test"], seeds[m][k], o)) for k in KS] for m in METHODS}
        if progress:
            print(f"{o} done", flush=True)
    return dict(a_mean=ctx["a_mean"], results=results)


def main():
    out = run()
    save_json("parity_sweep_budget", dict(config=CONFIG, mu_low=MU_LOW, **out))
    plot(out["results"], out["a_mean"]["L"])


def run_draw(draw):
    return run(draw, progress=False)


def plot_multi(agg, n_draws):
    results, mean_a_low = agg["results"], agg["a_mean"]["L"][0]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            line_cells(axes[row, 0], KS, [r["frac"] for r in results[o][m]], STYLE[m], m, markevery=3)
        for m in ("DP greedy", "Total greedy"):
            line_cells(axes[row, 1], KS, [r["rates"]["H"] for r in results[o][m]], STYLE[m], m, markevery=3)
            line_cells(axes[row, 1], KS, [r["rates"]["L"] for r in results[o][m]], STYLE[m], f"{m} (L)",
                       markevery=3, linestyle="--")
        axes[row, 0].set_ylabel(f"fraction of exposed {o}")
        axes[row, 1].set_ylabel(f"group {o} rate")
    axes[1, 1].axhline(mean_a_low, color=MUTED, linewidth=0.8, linestyle=":")
    axes[1, 1].annotate(f"mean $a_v$ in L = {mean_a_low:.2f}", (KS[0], mean_a_low), xytext=(0, 3),
                        textcoords="offset points", ha="left", color=MUTED, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("budget k")
    axes[0, 0].set_title(rf"Total blocked, $\mu_L$={MU_LOW}")
    axes[0, 1].set_title("Group rates, DP vs total greedy (solid H, dashed L)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.text(0.5, -0.01, f"{n_draws} networks, bands = 95% CI", ha="center", fontsize=7, color=MUTED)
    save(fig, "parity_sweep_budget_multidraw")

    rows = [(o, m, k, *(fmt_ci(x) for x in (r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"])))
            for o in OUTCOMES for m in METHODS for k, r in zip(KS, results[o][m]) if k % 5 == 0 or k == 1]
    save_table("parity_sweep_budget_multidraw", ["outcome", "method", "k", "frac", "dp_gap", "r_H", "r_L"], rows)


def plot(results, mean_a_low):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True)
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            line(axes[row, 0], KS, [r["frac"] for r in results[o][m]], m, markevery=3)
        for m in ("DP greedy", "Total greedy"):
            line(axes[row, 1], KS, [r["rates"]["H"] for r in results[o][m]], m, markevery=3)
            line(axes[row, 1], KS, [r["rates"]["L"] for r in results[o][m]], m, markevery=3,
                 linestyle="--", label=f"{m} (L)")
        axes[row, 0].set_ylabel(f"fraction of exposed {o}")
        axes[row, 1].set_ylabel(f"group {o} rate")
    # Converted-rate ceiling (plus seeds' own share); does not apply to saved.
    axes[1, 1].axhline(mean_a_low, color=MUTED, linewidth=0.8, linestyle=":")
    axes[1, 1].annotate(f"mean $a_v$ in L = {mean_a_low:.2f}", (KS[0], mean_a_low), xytext=(0, 3),
                        textcoords="offset points", ha="left", color=MUTED, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("budget k")
    axes[0, 0].set_title(rf"Total blocked, $\mu_L$={MU_LOW}")
    axes[0, 1].set_title("Group rates, DP vs total greedy (solid H, dashed L)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03))
    save(fig, "parity_sweep_budget")

    rows = [(o, m, r["k"], r["frac"], r["dp_gap"], r["rates"]["H"], r["rates"]["L"])
            for o in OUTCOMES for m in METHODS for r in results[o][m] if r["k"] % 5 == 0 or r["k"] == 1]
    save_table("parity_sweep_budget", ["outcome", "method", "k", "frac", "dp_gap", "r_H", "r_L"], rows)


if __name__ == "__main__":
    args = cli()
    if args.draws == 1:
        if args.plot_only:
            data = json.loads((RESULTS / "parity_sweep_budget.json").read_text())
            plot(data["results"], data["a_mean"]["L"])
        else:
            main()
    else:
        name = "parity_sweep_budget_multidraw"
        if args.plot_only:
            rows = json.loads((RESULTS / f"{name}.json").read_text())["rows"]
        else:
            rows = run_tasks(run_draw, [(d,) for d in range(args.draws)], processes=args.processes)
            save_json(name, dict(config=CONFIG, mu_low=MU_LOW, ks=KS, rows=rows))
        plot_multi(aggregate(rows), len(rows))
