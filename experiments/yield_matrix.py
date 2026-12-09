"""A better analytic model (roadmap goal 2): replace the ceiling model's single yield b
with a yield matrix beta[g][h], the expected number of nodes of group h saved (or
converted) by one truth seed in group g, which captures spillover between groups
(including shielding).

Calibration, on the training worlds of each instance (two variants):
  first-seed  every candidate is evaluated alone; beta[g][h] is the mean count in h
              over the N_CAL candidates of g with the largest total (the seeds a
              greedy method would reach for first). Ignores overlap between seeds.
  budget-k    those same k candidates of g are evaluated together and beta[g][h] is
              their count in h divided by k: the per-seed yield when the whole budget
              goes to g, so overlap and saturation at budget k are built in.

Prediction: with k_L = x seeds in L and k - x in H, group h gets
min(beta[H][h] (k - x) + beta[L][h] x, cap_h) (cap = E_h for saved, a_h E_h for
converted). Enumerating x = 0..k gives the total-optimal split, the maximin split
(max worst rate, ties by total) and the predicted price of fairness. In closed form,
maximin is free (x = 0) exactly when beta[H][L] / E_L >= beta[H][H] / E_H: H seeds alone
already give L at least H's rate. The ceiling model is the special case beta[H][L] =
beta[L][H] = 0, beta[g][g] = b a_g.

Instances are the same as the homophily sweep (sweep_homophily, mu_L = 0.3) and the
acceptance sweep (maximin_sweep_acceptance --draws 20, p_out/p_in = 0.2), and
predictions are compared with the measured worst-first PoF and seeds in L there, so
those two results files must exist.

Run:  python -m experiments.yield_matrix [--processes 8]     (a few minutes)
      python -m experiments.yield_matrix --plot-only
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from experiments import sweep_homophily
from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, save_table, setup
from experiments.maximin_common import MAXIMIN_CONFIG
from experiments.maximin_plotting import MUTED, STYLE as MM_STYLE, save
from experiments.plotting import line_ci
from experiments.runner import cli, fmt_ci, mean_ci, run_tasks

NAME = "yield_matrix"
K = 10
N_CAL = 10
CALS = ("first-seed", "budget-k")
IDX = {"saved": 0, "converted": 1}
GROUPS = ("H", "L")
STYLE = {
    "Measured (worst-first)": MM_STYLE["Worst-first greedy"],
    "Yield matrix, first-seed": dict(color="#1baf7a", marker="^", linestyle="--"),
    "Yield matrix, budget-k": dict(color="#eb6834", marker="s", linestyle="--"),
    "Ceiling model": dict(color="#52514e", marker="x", linestyle=":"),
}


def calibrate(ctx):
    """{calibration: {outcome: beta[g][h]}} from yields on the training worlds."""
    ev, groups = ctx["train"], ctx["groups"]
    single = {v: ev.evaluate([v]) for v in ctx["candidates"]}
    beta = {c: {} for c in CALS}
    for o in OUTCOMES:
        for c in CALS:
            beta[c][o] = {}
        for g in GROUPS:
            pool = [v for v in ctx["candidates"] if groups[v] == g]
            top = sorted(pool, key=lambda v: -sum(single[v][IDX[o]].values()))[:N_CAL]
            beta["first-seed"][o][g] = {h: float(np.mean([single[v][IDX[o]][h] for v in top])) for h in GROUPS}
            together = ev.evaluate(top[:K])[IDX[o]]
            beta["budget-k"][o][g] = {h: together[h] / K for h in GROUPS}
    return beta


def predict(beta, exposed, cap, k=K):
    """Predicted counts for every split x = k_L, and the total-optimal and maximin splits."""
    inf = [h for h in GROUPS if exposed[h] > 0]
    rows = []
    for x in range(k + 1):
        counts = {h: min(beta["H"][h] * (k - x) + beta["L"][h] * x, cap[h]) for h in GROUPS}
        rates = {h: counts[h] / exposed[h] for h in inf}
        rows.append(dict(x=x, total=sum(counts[h] for h in inf), worst=min(rates.values())))
    tot = max(rows, key=lambda r: (r["total"], -r["x"]))
    mm = max(rows, key=lambda r: (round(r["worst"], 12), r["total"], -r["x"]))
    return dict(k_L_total=tot["x"], k_L_maximin=mm["x"], pof=tot["total"] / mm["total"] if mm["total"] > 0 else np.nan,
                free=mm["x"] == 0)


def one_task(sweep, x, draw):
    """Calibrate and predict on one instance of the homophily (x = ratio) or acceptance (x = mu_L) sweep."""
    if sweep == "homophily":
        cfg, mu = sweep_homophily.config(x), sweep_homophily.MU_LOW
    else:
        cfg, mu = MAXIMIN_CONFIG, x
    ctx = setup(mu, cfg, draw=draw)
    beta = calibrate(ctx)
    e = ctx["train"].exposed
    a = ctx["a_mean"]
    out = dict(sweep=sweep, x=x, draw=draw, beta=beta, exposed=e, a_mean=a, pred={c: {} for c in CALS})
    for o in OUTCOMES:
        cap = {h: e[h] * (a[h] if o == "converted" else 1.0) for h in GROUPS}
        for c in CALS:
            out["pred"][c][o] = predict(beta[c][o], e, cap)
    E = sum(e.values())
    out["ceiling_pof"] = (e["H"] + a["H"] / a["L"] * e["L"]) / E if e["L"] > 0 else 1.0
    return out


def measured():
    """{(sweep, x, draw): {outcome: (worst-first PoF, worst-first seeds in L)}} from the earlier runs."""
    m = {}
    for r in json.loads((RESULTS / "sweep_homophily.json").read_text())["rows"]:
        m[("homophily", r["ratio"], r["draw"])] = {
            o: (r["results"][o]["Total greedy"]["frac"] / r["results"][o]["Worst-first greedy"]["frac"],
                r["results"][o]["Worst-first greedy"]["n_low"]) for o in OUTCOMES}
    from experiments.maximin_sweep_acceptance import MU_LOW
    for d, r in enumerate(json.loads((RESULTS / "maximin_sweep_acceptance_multidraw.json").read_text())["rows"]):
        for i, mu in enumerate(MU_LOW):
            m[("acceptance", mu, d)] = {
                o: (r["results"][o]["Total greedy"][i]["frac"] / r["results"][o]["Worst-first greedy"][i]["frac"],
                    r["results"][o]["Worst-first greedy"][i]["n_low"]) for o in OUTCOMES}
    return m


def series(rows, meas, sweep, xs, o):
    """Per x: measured worst-first PoF and seeds in L, and each model's prediction, mean and CI over draws."""
    out = []
    for x in xs:
        sel = [r for r in rows if r["sweep"] == sweep and r["x"] == x and (sweep, x, r["draw"]) in meas]
        pm = [meas[(sweep, x, r["draw"])][o][0] for r in sel]
        p = dict(measured=mean_ci(pm), k_meas=mean_ci([meas[(sweep, x, r["draw"])][o][1] for r in sel]),
                 ceiling=mean_ci([r["ceiling_pof"] for r in sel]),
                 err_ceiling=mean_ci([abs(r["ceiling_pof"] - m) for r, m in zip(sel, pm)]), n=len(sel))
        for c in CALS:
            p[c] = mean_ci([r["pred"][c][o]["pof"] for r in sel])
            p[f"k_{c}"] = mean_ci([r["pred"][c][o]["k_L_maximin"] for r in sel])
            p[f"free_{c}"] = float(np.mean([r["pred"][c][o]["free"] for r in sel]))
            p[f"err_{c}"] = mean_ci([abs(r["pred"][c][o]["pof"] - m) for r, m in zip(sel, pm)])
            p[f"beta_{c}"] = {g: {h: float(np.mean([r["beta"][c][o][g][h] for r in sel])) for h in GROUPS} for g in GROUPS}
        out.append(p)
    return out


LINES = (("Measured (worst-first)", "measured"), ("Yield matrix, first-seed", "first-seed"),
         ("Yield matrix, budget-k", "budget-k"), ("Ceiling model", "ceiling"))


def plot(rows):
    from experiments.maximin_sweep_acceptance import MU_LOW
    meas = measured()
    ratios = sweep_homophily.RATIOS
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), gridspec_kw=dict(wspace=0.3, hspace=0.35))
    all_series = {}
    for row, o in enumerate(OUTCOMES):
        for col, (sweep, xs) in enumerate((("homophily", ratios), ("acceptance", MU_LOW))):
            s = series(rows, meas, sweep, xs, o)
            all_series[(sweep, o)] = (xs, s)
            ax = axes[row, col]
            for label, key in LINES:
                line_ci(ax, xs, *zip(*[p[key] for p in s]), STYLE[label], label)
            ax.axhline(1, color=MUTED, linewidth=0.8, linestyle=":")
            ax.set_ylabel(f"price of fairness ({o})")
            if sweep == "homophily":
                ax.set_xscale("log")
                ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
                ax.minorticks_off()
                ax.set_xlabel(r"$p_{out}/p_{in}$ ($\mu_L$ = 0.3)")
            else:
                ax.invert_xaxis()
                ax.set_xlabel(r"$\mu_L$ ($p_{out}/p_{in}$ = 0.2)")
    axes[0, 0].set_title(f"Homophily sweep, k={K}")
    axes[0, 1].set_title(f"Acceptance sweep, k={K}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    n = max(p["n"] for _, s in all_series.values() for p in s)
    fig.text(0.5, -0.02, f"Maximin price of fairness; {n} networks per point, bands = 95% CI; models calibrated on training worlds",
             ha="center", fontsize=7, color=MUTED)
    save(fig, NAME)

    table = []
    for (sweep, o), (xs, s) in all_series.items():
        for x, p in zip(xs, s):
            b = p["beta_budget-k"]
            table.append((sweep, o, f"{x:g}", fmt_ci(p["measured"]), fmt_ci(p["first-seed"]), fmt_ci(p["budget-k"]),
                          fmt_ci(p["ceiling"]), fmt_ci(p["k_meas"], 1), fmt_ci(p["k_first-seed"], 1), fmt_ci(p["k_budget-k"], 1),
                          f"{p['free_budget-k']:.2f}",
                          f"{b['H']['H']:.1f} / {b['H']['L']:.1f} / {b['L']['H']:.1f} / {b['L']['L']:.1f}"))
    save_table(NAME, ["sweep", "outcome", "x", "measured PoF", "first-seed PoF", "budget-k PoF", "ceiling PoF",
                      "measured seeds in L", "first-seed seeds in L", "budget-k seeds in L", "budget-k: share free",
                      "budget-k beta HH / HL / LH / LL"], table)
    with open(FIGURES / f"{NAME}.md", "a") as f:
        f.write("\nMean absolute error of the predicted PoF against the measured worst-first PoF (per network, then averaged over the sweep).\n\n")
        f.write("| sweep | outcome | first-seed | budget-k | ceiling model |\n|---|---|---|---|---|\n")
        for (sweep, o), (xs, s) in all_series.items():
            sel = [r for r in rows if r["sweep"] == sweep and (sweep, r["x"], r["draw"]) in meas]
            m = [meas[(sweep, r["x"], r["draw"])][o][0] for r in sel]
            cells = [fmt_ci(mean_ci([abs(r["pred"][c][o]["pof"] - v) for r, v in zip(sel, m)])) for c in CALS]
            cells.append(fmt_ci(mean_ci([abs(r["ceiling_pof"] - v) for r, v in zip(sel, m)])))
            f.write(f"| {sweep} | {o} | " + " | ".join(cells) + " |\n")


if __name__ == "__main__":
    args = cli()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        from experiments.maximin_sweep_acceptance import MU_LOW
        meas = measured()
        tasks = sorted({k for k in meas}, key=lambda t: (t[0], t[1], t[2]))
        rows = run_tasks(one_task, tasks, processes=args.processes)
        save_json(NAME, dict(config=MAXIMIN_CONFIG, k=K, n_cal=N_CAL, rows=rows))
    plot(rows)
