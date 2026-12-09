"""Test Propositions 3 and 4 (docs/propositions.md) on the lambda grid.

Prop. 3: on the region r_H >= r_L, F_lambda can prefer a Pareto-dominated
outcome only when lambda > w_H. Prediction: DP greedy's (r_H, r_L) is
dominated by another method's on the same draw (total greedy or worst-first,
same test worlds) mostly for lambda > w_H. Greedy is not an exact maximizer, so
this is a prediction, not a consequence.

Prop. 4: in the ceiling model F_lambda jumps from "all seeds in H" to "equal
rates" at lambda* = w_H w_L (b_H - b_L) / (b_H w_L + b_L w_H). We estimate the
per-seed yields b_g on each draw as the best single seed's within-group count
in group g (training worlds; as in the exploratory paper's first-seed yields)
and compare lambda* with where DP greedy's seeds in L rise.

Run:  python -m experiments.parity_theory_checks [--plot-only]
Needs results/parity_lambda_grid.json.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, setup
from experiments.maximin_common import MAXIMIN_CONFIG
from experiments.maximin_plotting import save
from experiments.parity_lambda_grid import KS, LAMBDAS, MU_LOWS
from experiments.runner import mean_ci, run_tasks

NAME = "parity_theory_checks"
TOL = 0.005  # a dominating outcome must be ahead by more than this in at least one group
MU_COLORS = {0.3: "#8f3510", 0.5: "#eb6834", 0.7: "#f2a27e"}
_IDX = {"saved": 0, "converted": 1}


def dominated(r, others, tol=TOL):
    """Is rate dict r Pareto-dominated by any rate dict in others?"""
    for q in others:
        if all(q[g] >= r[g] for g in r) and any(q[g] > r[g] + tol for g in r):
            return True
    return False


def yields(mu_low, draw):
    """Best single seed's within-group count per group and outcome (training worlds),
    plus training exposure shares. Runs in a worker."""
    ctx = setup(mu_low, MAXIMIN_CONFIG, draw=draw)
    tr, g = ctx["train"], ctx["groups"]
    best = {o: {"H": 0.0, "L": 0.0} for o in OUTCOMES}
    for v in ctx["candidates"]:
        counts = tr.evaluate([v])
        for o in OUTCOMES:
            c = counts[_IDX[o]][g[v]]
            best[o][g[v]] = max(best[o][g[v]], c)
    E = sum(tr.exposed.values())
    return dict(mu_low=mu_low, draw=draw, b=best, w={h: tr.exposed[h] / E for h in ("H", "L")})


def lam_star(bH, bL, wH, wL):
    return wH * wL * (bH - bL) / (bH * wL + bL * wH) if bH > bL else 0.0


def equal_rate_share(bH, bL, wH, wL):
    """Ceiling model's equal-rate split: share of the budget placed in L (Claim 1 / Prop. 4)."""
    return (bH / wH) / (bH / wH + bL / wL)


def analyze(grid_rows, yield_rows):
    refs = {(r["mu_low"], r["draw"]): r for r in grid_rows if r["lam"] is None}
    out = dict(dom={}, n_low={}, w_H={}, lam_star={}, lam_star_acc={}, eq_share={}, wf_low={})
    for mu in MU_LOWS:
        wh = [r["exposed"]["H"] / sum(r["exposed"].values()) for r in refs.values() if r["mu_low"] == mu]
        out["w_H"][mu] = mean_ci(wh)
        ys = [y for y in yield_rows if y["mu_low"] == mu]
        for o in OUTCOMES:
            out["lam_star"][(o, mu)] = mean_ci([lam_star(y["b"][o]["H"], y["b"][o]["L"], y["w"]["H"], y["w"]["L"]) for y in ys])
            out["eq_share"][(o, mu)] = mean_ci([equal_rate_share(y["b"][o]["H"], y["b"][o]["L"], y["w"]["H"], y["w"]["L"]) for y in ys])
            for k in KS:
                out["wf_low"][(o, mu, k)] = mean_ci([r["results"][o]["Worst-first greedy"][str(k)]["n_low"]
                                                     for r in refs.values() if r["mu_low"] == mu])
        # acceptance-only yields (b_g = b a_g): realized group means of a_v from the config's draw
        a_ratio = MAXIMIN_CONFIG["mu_high"] / mu
        out["lam_star_acc"][mu] = mean_ci([lam_star(a_ratio, 1.0, y["w"]["H"], y["w"]["L"]) for y in ys])
        for o in OUTCOMES:
            for k in KS:
                for lam in LAMBDAS:
                    flags, nl = [], []
                    for row in grid_rows:
                        if row["mu_low"] != mu or row["lam"] != lam:
                            continue
                        r = row["results"][o]["DP greedy"][str(k)]
                        ref = refs[(mu, row["draw"])]["results"][o]
                        others = [ref[m][str(k)]["rates"] for m in ("Total greedy", "Worst-first greedy")]
                        flags.append(float(dominated(r["rates"], others)))
                        nl.append(r["n_low"])
                    out["dom"][(o, mu, k, lam)] = mean_ci(flags)
                    out["n_low"][(o, mu, k, lam)] = mean_ci(nl)
    return out


def plot(grid_rows, yield_rows):
    a = analyze(grid_rows, yield_rows)
    k = 10
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), gridspec_kw=dict(wspace=0.3, hspace=0.45))
    x = np.arange(len(LAMBDAS))
    for i, o in enumerate(OUTCOMES):
        for mu in MU_LOWS:
            c = MU_COLORS[mu]
            axes[i, 0].plot(x, [a["dom"][(o, mu, k, l)][0] for l in LAMBDAS], color=c, marker="s", markersize=3,
                            label=rf"$\mu_L$={mu:g}")
            axes[i, 1].plot(x, [a["n_low"][(o, mu, k, l)][0] for l in LAMBDAS], color=c, marker="s", markersize=3,
                            label=rf"$\mu_L$={mu:g}")
        wh = np.mean([a["w_H"][mu][0] for mu in MU_LOWS])
        axes[i, 0].axvline(np.interp(wh, LAMBDAS, x), color="#52514e", linestyle="--", linewidth=0.8)
        axes[i, 0].annotate(f"$w_H$≈{wh:.2f}", (np.interp(wh, LAMBDAS, x), 0.95), xytext=(3, 0), textcoords="offset points",
                            fontsize=6, color="#52514e", va="top")
        for mu in MU_LOWS:
            ls = a["lam_star"][(o, mu)][0]
            axes[i, 1].plot(np.interp(ls, LAMBDAS, x), -0.4, marker="^", color=MU_COLORS[mu], clip_on=False, markersize=5)
        axes[i, 0].set_ylim(-0.03, 1.03)
        axes[i, 0].set_ylabel("share of draws dominated")
        axes[i, 1].set_ylabel(f"seeds in L (of {k})")
        axes[i, 0].set_title(f"{o.capitalize()}: DP greedy Pareto-dominated")
        axes[i, 1].set_title(f"{o.capitalize()}: DP greedy's seeds in L (▲ = λ*)")
        for ax in axes[i]:
            ax.set_xticks(x, [f"{l:g}" for l in LAMBDAS])
            ax.set_xlabel("λ (not to scale)")
    axes[0, 1].legend(loc="upper left", frameon=False, fontsize=6.5)
    n = len({r["draw"] for r in grid_rows})
    fig.text(0.5, -0.01, f"k={k}; {n} draws; dominated = total greedy or worst-first is at least as good for both groups "
             f"and better by >{TOL} for one, on the same draw", ha="center", fontsize=6.5, color="#52514e")
    save(fig, NAME)

    def fmt(c):
        m, h = c
        return f"{m:.2f} ± {h:.2f}" if np.isfinite(h) else f"{m:.2f}"

    lines = [f"# Theory checks on the λ grid ({n} draws)\n",
             "## Exposure share and λ* per μ_L\n",
             "| μ_L | w_H | λ* (first-seed yields, saved) | λ* (first-seed yields, converted) | λ* (acceptance only, b_g ∝ μ_g) |",
             "|---|---|---|---|---|"]
    for mu in MU_LOWS:
        lines.append(f"| {mu:g} | {fmt(a['w_H'][mu])} | {fmt(a['lam_star'][('saved', mu)])} | "
                     f"{fmt(a['lam_star'][('converted', mu)])} | {fmt(a['lam_star_acc'][mu])} |")
    lines += ["", "## Seeds in L: ceiling model's equal-rate split vs. simulation (Prop. 4 plateau)\n",
              "| outcome | μ_L | k | predicted (k × equal-rate share) | DP greedy λ=0.8 | DP greedy λ=0.9 | worst-first |",
              "|---|---|---|---|---|---|---|"]
    for o in OUTCOMES:
        for mu in MU_LOWS:
            for kk in KS:
                pm, ph = a["eq_share"][(o, mu)]
                lines.append(f"| {o} | {mu:g} | {kk} | {fmt((kk * pm, kk * ph))} | {fmt(a['n_low'][(o, mu, kk, 0.8)])} | "
                             f"{fmt(a['n_low'][(o, mu, kk, 0.9)])} | {fmt(a['wf_low'][(o, mu, kk)])} |")
    lines += ["", "## Share of draws where DP greedy is Pareto-dominated (by total greedy or worst-first, same draw)\n",
              "| outcome | μ_L | k | " + " | ".join(f"λ={l:g}" for l in LAMBDAS) + " |",
              "|---|---|---|" + "---|" * len(LAMBDAS)]
    for o in OUTCOMES:
        for mu in MU_LOWS:
            for kk in KS:
                lines.append(f"| {o} | {mu:g} | {kk} | " + " | ".join(fmt(a["dom"][(o, mu, kk, l)]) for l in LAMBDAS) + " |")
    lines += ["", "## DP greedy's mean seeds in L\n",
              "| outcome | μ_L | k | " + " | ".join(f"λ={l:g}" for l in LAMBDAS) + " |",
              "|---|---|---|" + "---|" * len(LAMBDAS)]
    for o in OUTCOMES:
        for mu in MU_LOWS:
            for kk in KS:
                lines.append(f"| {o} | {mu:g} | {kk} | " + " | ".join(f"{a['n_low'][(o, mu, kk, l)][0]:.1f}" for l in LAMBDAS) + " |")
    (FIGURES / f"{NAME}.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    grid = json.loads((RESULTS / "parity_lambda_grid.json").read_text())
    if args.plot_only:
        yield_rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        draws = sorted({r["draw"] for r in grid["rows"]})
        yield_rows = run_tasks(yields, [(mu, d) for mu in MU_LOWS for d in draws], processes=args.processes)
        save_json(NAME, dict(rows=yield_rows))
    plot(grid["rows"], yield_rows)


if __name__ == "__main__":
    main()
