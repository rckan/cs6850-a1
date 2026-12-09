"""Is moderate parity (lambda = 0.9, near w_H) robust across the parameter sweeps?

The lambda grid found the worst group's converted rate peaks at lambda ~
0.7-0.9, while the parameter sweeps (sweep_parameters.py) ran DP greedy only at
the strict lambda = 2. This reruns DP greedy at lambda = 0.9 on exactly the
same settings and draws, and compares it draw by draw with the stored results
for total greedy, worst-first and DP greedy at lambda = 2.

Run:  python -m experiments.parity_moderate_sweeps [--draws 20] [--processes 8]
      python -m experiments.parity_moderate_sweeps --plot-only
Needs results/sweep_parameters.json (same --draws).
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
from experiments.sweep_homophily import gap
from experiments.sweep_parameters import K, MU_LOW, SWEEPS, config

NAME = "parity_moderate_sweeps"
LAM = 0.9
MODERATE = f"DP greedy λ={LAM:g}"
MOD_STYLE = dict(color=STYLE["DP greedy"]["color"], marker="s", linestyle="--", markerfacecolor="white")


def one_task(param, value, draw):
    cfg = dict(config(param, value), lam=LAM)
    ctx = setup(MU_LOW, cfg, draw=draw)
    out = dict(param=param, value=value, draw=draw, results={})
    for o in OUTCOMES:
        s = seed_sets(ctx, [K], o, ("DP greedy",), cfg)["DP greedy"][K]
        r = measure(ctx["test"], s, o)
        out["results"][o] = dict(frac=r["frac"], min_rate=r["min_rate"], rates=r["rates"],
                                 gap=gap(r["rates"], ctx["test"].exposed),
                                 n_low=int((ctx["groups"][s] == "L").sum()), seeds=s)
    return out


def key(row):
    return (row["param"], row["value"], row["draw"])


def summarize(rows, base_rows):
    """{(param, outcome, method): {stat: [(mean, half) per value]}} with paired d_worst vs worst-first."""
    mod = {key(r): r for r in rows}
    base = {key(r): r for r in base_rows}
    methods = ("Worst-first greedy", "DP greedy", MODERATE)
    out = {}
    for param, (values, base_value, _) in SWEEPS.items():
        for o in OUTCOMES:
            for m in methods:
                st = {s: [] for s in ("pof", "min_rate", "d_worst", "n_low")}
                for v in values:
                    pk = (None, None) if v == base_value else (param, v)
                    vals = {s: [] for s in st}
                    for d in sorted({k[2] for k in base if k[:2] == pk}):
                        b = base[pk + (d,)]["results"][o]
                        r = mod[pk + (d,)]["results"][o] if m == MODERATE else b[m]
                        vals["pof"].append(b["Total greedy"]["frac"] / r["frac"] if r["frac"] > 0 else np.nan)
                        vals["min_rate"].append(r["min_rate"])
                        vals["d_worst"].append(r["min_rate"] - b["Worst-first greedy"]["min_rate"])
                        vals["n_low"].append(r["n_low"])
                    for s in st:
                        st[s].append(mean_ci(vals[s]))
                out[(param, o, m)] = st
    return out, methods


def plot(rows, base_rows):
    summ, methods = summarize(rows, base_rows)
    styles = {"Worst-first greedy": STYLE["Worst-first greedy"], "DP greedy": STYLE["DP greedy"], MODERATE: MOD_STYLE}
    labels = {"Worst-first greedy": "Worst-first greedy", "DP greedy": "DP greedy λ=2", MODERATE: MODERATE}
    fig, axes = plt.subplots(2, len(SWEEPS), figsize=(7.6, 3.8), sharey="row", gridspec_kw=dict(wspace=0.12, hspace=0.25))
    for j, (param, (values, base_value, xlabel)) in enumerate(SWEEPS.items()):
        for i, (stat, ylabel) in enumerate((("pof", "PoF (converted)"), ("min_rate", "worst converted rate"))):
            ax = axes[i, j]
            for m in methods:
                line_ci(ax, values, *zip(*summ[(param, "converted", m)][stat]), styles[m], labels[m])
            ax.axvline(base_value, color="#52514e", linewidth=0.6, linestyle="--")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)
    n = len({r["draw"] for r in rows})
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.02, rf"$\mu_L$={MU_LOW}, k={K}; {n} draws (same as the parameter sweeps), bands = 95% CI",
             ha="center", fontsize=7, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        mean, half = c
        return f"{mean:.3f} ± {half:.3f}" if np.isfinite(half) else f"{mean:.3f}"

    table = [(param, v, o, labels[m], *(fmt(summ[(param, o, m)][s][i]) for s in ("pof", "min_rate", "d_worst", "n_low")))
             for param, (values, _, _) in SWEEPS.items() for o in OUTCOMES for m in methods for i, v in enumerate(values)]
    save_table(NAME, ["parameter", "value", "outcome", "method", "PoF", "worst rate", "worst − worst-first's (paired)",
                      "seeds in L"], table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    base = json.loads((RESULTS / "sweep_parameters.json").read_text())
    if base["config"] != json.loads(json.dumps(MAXIMIN_CONFIG)):
        raise SystemExit("sweep_parameters results use a different config; rerun them first")
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        settings = [(None, None)] + [(p, v) for p, (vals, b, _) in SWEEPS.items() for v in vals if v != b]
        rows = run_tasks(one_task, [(p, v, d) for p, v in settings for d in range(args.draws)], processes=args.processes)
        save_json(NAME, dict(lam=LAM, rows=rows))
    plot(rows, base["rows"])


if __name__ == "__main__":
    main()
