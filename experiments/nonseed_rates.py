"""How much of a group's rate is its own truth seeds? (review item: seed self-counting)

Truth seeds count toward their own group's rate when they are exposed (Section 3
of the report). A seed in L adds about 1/E_L to r_L by itself, so a method that
puts many seeds in L can raise r_L without converting anyone else. For each seed
set we split L's rate into

    seeds' own share = sum over seeds v in L of Pr[v exposed] / E_L
    non-seed rate    = r_L - seeds' own share,

on the test worlds the rates were measured on. Seed sets come from the saved
results of parity_lambda_grid (total greedy, worst-first, DP greedy at every
lambda) and welfare_sweep; the base comparison's other methods (soft-min greedy,
DP greedy at lambda = 0.6 and 0.75; report Table 2) are recomputed, which is
exact because every run is deterministic given the draw.

Run:  python -m experiments.nonseed_rates [--processes 8]
      python -m experiments.nonseed_rates --plot-only   (re-reads results/nonseed_rates.json)
Needs results/parity_lambda_grid.json and results/welfare_sweep.json.
To apply to another experiment (e.g. Political Blogs), call seed_share(ctx, seeds, "L")
with that experiment's ctx and stored seeds.
"""

import argparse
import json

import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, setup
from experiments.maximin_common import MAXIMIN_CONFIG, measure, seed_sets
from experiments.parity_lambda_grid import KS, MU_LOWS
from experiments.runner import mean_ci, run_tasks

NAME = "nonseed_rates"
EXTRA = {"Soft-min greedy": None, "DP greedy λ=0.6": 0.6, "DP greedy λ=0.75": 0.75}  # base comparison only


def seed_share(ctx, seeds, group="L"):
    """Expected number of exposed seeds in `group`, over the group's exposure (test worlds)."""
    p_exp = np.mean(ctx["test"].baseline, axis=0)
    E = ctx["test"].exposed[group]
    return float(sum(p_exp[v] for v in seeds if ctx["groups"][v] == group) / E) if E > 0 else float("nan")


def one_task(mu_low, draw, grid_rows, welfare_rows):
    ctx = setup(mu_low, MAXIMIN_CONFIG, draw=draw)
    out = []

    def add(method, k, o, r):
        own = seed_share(ctx, r["seeds"], "L")
        out.append(dict(mu_low=mu_low, draw=draw, method=method, k=int(k), outcome=o, r_L=r["rates"]["L"],
                        r_H=r["rates"]["H"], frac=r["frac"], min_rate=r["min_rate"], own=own, nonseed=r["rates"]["L"] - own,
                        n_low=int(sum(ctx["groups"][v] == "L" for v in r["seeds"]))))

    for row in grid_rows:
        for o in OUTCOMES:
            for k in KS:
                if row["lam"] is None:
                    for m in ("Total greedy", "Worst-first greedy"):
                        add(m, k, o, row["results"][o][m][str(k)])
                else:
                    add(f"DP greedy λ={row['lam']:g}", k, o, row["results"][o]["DP greedy"][str(k)])
    for row in welfare_rows:
        for o in OUTCOMES:
            for k in KS:
                add(f"Welfare α={row['alpha']:g}", k, o, row["results"][o][str(k)])
    if mu_low == 0.3:
        for m, lam in EXTRA.items():
            cfg = dict(MAXIMIN_CONFIG) if lam is None else dict(MAXIMIN_CONFIG, lam=lam)
            base = "Soft-min greedy" if lam is None else "DP greedy"
            for o in OUTCOMES:
                s = seed_sets(ctx, [10], o, (base,), cfg)[base][10]
                r = measure(ctx["test"], s, o)
                add(m, 10, o, dict(seeds=s, rates=r["rates"], frac=r["frac"], min_rate=r["min_rate"]))
    return out


def summarize(rows):
    """{(outcome, mu, k, method): stats}, with the non-seed rate paired against total greedy's on each draw."""
    tg = {(r["outcome"], r["mu_low"], r["k"], r["draw"]): r for r in rows if r["method"] == "Total greedy"}
    groups = {}
    for r in rows:
        groups.setdefault((r["outcome"], r["mu_low"], r["k"], r["method"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        o, mu, k, _ = key
        d_ns = [r["nonseed"] - tg[(o, mu, k, r["draw"])]["nonseed"] for r in rs]
        out[key] = dict(n=len(rs), r_L=mean_ci([r["r_L"] for r in rs]), own=mean_ci([r["own"] for r in rs]),
                        nonseed=mean_ci([r["nonseed"] for r in rs]), d_nonseed=mean_ci(d_ns),
                        min_rate=mean_ci([r["min_rate"] for r in rs]), frac=mean_ci([r["frac"] for r in rs]),
                        n_low=mean_ci([r["n_low"] for r in rs]))
    return out


ORDER = ["Total greedy", "Worst-first greedy", "Soft-min greedy", "DP greedy λ=0.5", "DP greedy λ=0.6",
         "DP greedy λ=0.7", "DP greedy λ=0.75", "DP greedy λ=0.8", "DP greedy λ=0.9", "DP greedy λ=1",
         "DP greedy λ=2", "DP greedy λ=8", "Welfare α=0", "Welfare α=-1", "Welfare α=-3", "Welfare α=-7",
         "Welfare α=-15"]


def report(rows):
    s = summarize(rows)

    def fmt(c):
        m, h = c
        return f"{m:.3f} ± {h:.3f}" if np.isfinite(h) else f"{m:.3f}"

    lines = ["# L's rate split into the seeds' own share and the rest\n",
             "Seeds' own share = expected exposed seeds in L / E_L (test worlds). Non-seed = r_L − own share. "
             "\"Δ non-seed\" is paired against total greedy on the same draw (negative: the method converts fewer "
             "non-seed L nodes than fairness-blind seeding). Means ± 95% CI over 20 draws.\n"]
    for o in ("converted", "saved"):
        for mu in MU_LOWS:
            for k in KS:
                ms = [m for m in ORDER if (o, mu, k, m) in s]
                if not ms:
                    continue
                lines += [f"\n## {o}, μ_L = {mu:g}, k = {k}\n",
                          "| method | seeds in L | r_L | seeds' own share | non-seed r_L | Δ non-seed vs total greedy | worst rate | frac |",
                          "|---|---|---|---|---|---|---|---|"]
                for m in ms:
                    t = s[(o, mu, k, m)]
                    lines.append(f"| {m} | {t['n_low'][0]:.1f} | {fmt(t['r_L'])} | {fmt(t['own'])} | {fmt(t['nonseed'])} | "
                                 f"{fmt(t['d_nonseed'])} | {fmt(t['min_rate'])} | {fmt(t['frac'])} |")
    (FIGURES / f"{NAME}.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        grid = json.loads((RESULTS / "parity_lambda_grid.json").read_text())["rows"]
        welfare = json.loads((RESULTS / "welfare_sweep.json").read_text())["rows"]
        draws = sorted({r["draw"] for r in grid})
        tasks = [(mu, d, [r for r in grid if r["mu_low"] == mu and r["draw"] == d],
                  [r for r in welfare if r["mu_low"] == mu and r["draw"] == d]) for mu in MU_LOWS for d in draws]
        rows = [r for chunk in run_tasks(one_task, tasks, processes=args.processes) for r in chunk]
        save_json(NAME, dict(rows=rows))
    report(rows)


if __name__ == "__main__":
    main()
