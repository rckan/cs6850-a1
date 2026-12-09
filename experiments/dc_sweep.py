"""Diversity constraints (roadmap goal 3), in simulation and in the ceiling model,
against total greedy and worst-first (maximin). Welfare is experiments/welfare_sweep.py.

Diversity constraints (DC, Tsang et al.): each group must reach at least the rate it
could get on its own with a size-proportional share of the budget (k_c = k n_c / n,
seeded inside c); subject to that, maximize total. Greedy first shrinks the shortfall,
then maximizes total (seeding.dc_greedy). DC does not compensate for low receptiveness,
so we expect total <= DC <= maximin in price of fairness.

Ceiling model (converted only, no saturation): DC puts exactly n_L/n of the seeds in L,
maximin k_g ~ w_g / a_g (fairblock.ceiling). Each draw's prediction uses its realized
mean acceptance and test exposure shares.

Same networks, rumor seeds and worlds as maximin_sweep_acceptance (draw d of both is the
same instance), k = 10.

Run:  python -m experiments.dc_sweep --draws 20 [--processes 8]
      python -m experiments.dc_sweep --plot-only
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure
from experiments.maximin_plotting import MUTED, STYLE as MM_STYLE, save
from experiments.plotting import line_ci
from experiments.runner import cli, fmt_ci, mean_ci, run_tasks
from fairblock import ceiling, metrics, seeding

NAME = "dc_sweep"
MU_LOW = [0.8, 0.6, 0.45, 0.3, 0.15]
K = 10
TRADEOFF_MU = 0.3


METHODS = ("Total greedy", "DC greedy", "Worst-first greedy")
FAIR = METHODS[1:]

STYLE = {
    "Total greedy": MM_STYLE["Total greedy"],
    "DC greedy": dict(color="#eb6834", marker="s"),
    "Worst-first greedy": MM_STYLE["Worst-first greedy"],
}


def one_task(mu_low, draw):
    cfg = MAXIMIN_CONFIG
    ctx = setup(mu_low, cfg, draw=draw)
    train, test, cands, groups = ctx["train"], ctx["test"], ctx["candidates"], ctx["groups"]
    e = test.exposed
    E = sum(e.values())
    w = {g: e[g] / E for g in e}
    nu = {g: float((groups == g).mean()) for g in ("H", "L")}
    a = ctx["a_mean"]
    out = dict(mu_low=mu_low, draw=draw, exposed=e, a_mean=a, nu=nu, results={}, ceiling={})
    for o in OUTCOMES:
        orders = {
            "Total greedy": seeding.greedy(train, cands, K, lambda s, e: metrics.total_saved(s), o),
            "Worst-first greedy": seeding.worst_first_greedy(train, cands, K, o, cfg["tol"], "total"),
        }
        orders["DC greedy"], targets = seeding.dc_greedy(train, ctx["G"], groups, cands, K, o)
        res = {}
        for m in METHODS:
            s = orders[m]
            r = measure(test, s, o)
            counts = test.evaluate(s)[{"saved": 0, "converted": 1}[o]]
            res[m] = dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"],
                          n_low=int((groups[s] == "L").sum()), seeds=s,
                          dc_shortfall=metrics.dc_shortfall(counts, test.exposed, targets))
        best = res["Total greedy"]["frac"]
        for m in METHODS:
            res[m]["pof"] = best / res[m]["frac"] if res[m]["frac"] > 0 else float("nan")
        out["results"][o] = dict(methods=res, dc_targets=targets)
    # Ceiling-model predictions (converted), from this draw's realized w, a, nu.
    cm = {"DC greedy": ceiling.dc_allocation(w, a, nu)}
    cm["Worst-first greedy"] = ceiling.maximin_allocation(w, a)
    out["ceiling"] = {m: dict(pof=ceiling.pof(w, a, sh), worst_ratio=ceiling.worst_ratio(w, a, sh), k_L=K * sh["L"])
                      for m, sh in cm.items()}
    return out


def stat(rows, mu, o, m, key):
    vals = []
    for r in rows:
        if r["mu_low"] != mu:
            continue
        x = r["results"][o]["methods"][m]
        if key == "worst_ratio":
            rr = [x["rates"][g] for g in metrics.infected(r["exposed"])]
            vals.append(min(rr) / max(rr) if max(rr) > 0 else np.nan)
        else:
            vals.append(x[key])
    return mean_ci(vals)


def ceil_stat(rows, mu, m, key):
    return mean_ci([r["ceiling"][m][key] for r in rows if r["mu_low"] == mu])


def plot(rows):
    n_draws = len({r["draw"] for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.8), gridspec_kw=dict(wspace=0.4, hspace=0.35))
    for row, o in enumerate(OUTCOMES):
        for m in METHODS:
            if m in FAIR:
                line_ci(axes[row, 0], MU_LOW, *zip(*[stat(rows, mu, o, m, "pof") for mu in MU_LOW]), STYLE[m], m)
            line_ci(axes[row, 1], MU_LOW, *zip(*[stat(rows, mu, o, m, "min_rate") for mu in MU_LOW]), STYLE[m], m)
        axes[row, 0].axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
        axes[row, 0].set_ylabel(f"price of fairness ({o})")
        axes[row, 1].set_ylabel(f"worst group's {o} rate")
        for ax in axes[row, :2]:
            ax.set_xlabel(r"$\mu_L$ ($\mu_H$ = 0.8)")
            ax.invert_xaxis()
        # Trade-off at one mu_L: PoF (x) vs worst-group rate (y), every method one point.
        ax = axes[row, 2]
        pts = [(stat(rows, TRADEOFF_MU, o, m, "pof"), stat(rows, TRADEOFF_MU, o, m, "min_rate")) for m in METHODS]
        for m, ((px, hx), (py, hy)) in zip(METHODS, pts):
            ax.errorbar(px, py, xerr=hx, yerr=hy, linestyle="none", elinewidth=0.6, capsize=0,
                        **{k: v for k, v in STYLE[m].items() if k != "linestyle"})
        ax.set_xlabel(f"price of fairness ({o})")
        ax.set_ylabel(f"worst group's {o} rate")
        ax.set_title(rf"Trade-off at $\mu_L$={TRADEOFF_MU}", fontsize=7)
    axes[0, 0].set_title(f"Price of fairness, k={K}")
    axes[0, 1].set_title("Worst-group rate")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.text(0.5, -0.02, f"{n_draws} networks, bands and bars = 95% CI",
             ha="center", fontsize=7, color=MUTED)
    save(fig, NAME)

    table = [(o, m, mu, *(fmt_ci(stat(rows, mu, o, m, k)) for k in ("pof", "frac", "min_rate", "worst_ratio")),
              fmt_ci(stat(rows, mu, o, m, "n_low"), 1), fmt_ci(stat(rows, mu, o, m, "dc_shortfall")))
             for o in OUTCOMES for m in METHODS for mu in MU_LOW]
    save_table(NAME, ["outcome", "method", "mu_L", "PoF", "frac", "worst rate", "min/max rate", "seeds in L", "DC shortfall"], table)
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write("\nCeiling model (converted, no saturation) vs. simulation: PoF and seeds in L, mean ± 95% CI over draws.\n\n")
        f.write("| method | mu_L | model PoF | simulated PoF | model seeds in L | simulated seeds in L | model min/max rate | simulated min/max rate |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for m in FAIR:
            for mu in MU_LOW:
                f.write(f"| {m} | {mu:g} | {fmt_ci(ceil_stat(rows, mu, m, 'pof'))} | {fmt_ci(stat(rows, mu, 'converted', m, 'pof'))} "
                        f"| {fmt_ci(ceil_stat(rows, mu, m, 'k_L'), 1)} | {fmt_ci(stat(rows, mu, 'converted', m, 'n_low'), 1)} "
                        f"| {fmt_ci(ceil_stat(rows, mu, m, 'worst_ratio'))} | {fmt_ci(stat(rows, mu, 'converted', m, 'worst_ratio'))} |\n")


if __name__ == "__main__":
    args = cli()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        tasks = [(mu, d) for mu in MU_LOW for d in range(max(args.draws, 2))]
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=MAXIMIN_CONFIG, k=K, mu_low=MU_LOW, rows=rows))
    plot(rows)
