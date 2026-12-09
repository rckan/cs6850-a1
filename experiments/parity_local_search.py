"""Is parity's cost real, or an artifact of greedy? (extends roadmap goal 4)

Section "How far is greedy from optimal?" found DP greedy far from the best
F_lambda set on small graphs. Here a swap local search starts from DP greedy's
seeds and repeatedly makes the best single swap (one seed out, one candidate
in) that raises F_lambda on the training worlds, until no swap helps.

  small  On the brute-force section's 34-node instances (same setup, imported
         from brute_force_small: karate club and SBMs, 10 draws each), compare
         DP greedy and local search with the exhaustive F_lambda optimum for
         k = 2, 3, on the training worlds (pure optimization error).
  sbm    On the main 500-node SBM (mu_L = 0.3, k = 10, 20 draws), compare DP
         greedy and local search on the test worlds: F_lambda, total, rates
         and price of fairness against total greedy. If local search finds
         much better F_lambda sets at much lower cost, parity's high measured
         price was partly greedy's fault.

Run:  python -m experiments.parity_local_search [--draws 20] [--processes 8]
      python -m experiments.parity_local_search --plot-only
"""

import argparse
import itertools
import json

import numpy as np

from experiments.brute_force_small import CFG as SMALL_CFG
from experiments.brute_force_small import GRAPHS, context
from experiments.common import FIGURES, OUTCOMES, RESULTS, save_json, setup
from experiments.maximin_common import MAXIMIN_CONFIG
from experiments.runner import mean_ci, run_tasks
from fairblock import metrics, seeding

NAME = "parity_local_search"
IDX = {"saved": 0, "converted": 1}
SMALL_KS = [2, 3]
SMALL_DRAWS = 10
LAMS_SBM = [1.0, 2.0]
K_SBM = 10
MU_LOW = 0.3
MAX_PASSES = 30


def F(ev, seeds, outcome, lam):
    return metrics.parity_objective(ev.evaluate(list(seeds))[IDX[outcome]], ev.exposed, lam)


def local_search(ev, cands, start, outcome, lam):
    """Best-improvement single swaps on F_lambda until none improves (or MAX_PASSES).
    Returns (seeds, passes used)."""
    seeds = list(start)
    best = F(ev, seeds, outcome, lam)
    for it in range(MAX_PASSES):
        move = None
        for i, out_v in enumerate(seeds):
            for in_v in cands:
                if in_v in seeds:
                    continue
                trial = seeds[:i] + [in_v] + seeds[i + 1:]
                f = F(ev, trial, outcome, lam)
                if f > best + 1e-12:
                    best, move = f, trial
        if move is None:
            return seeds, it
        seeds = move
    return seeds, MAX_PASSES


def small_task(graph, draw):
    ctx = context(graph, draw)
    ev, cands, lam = ctx["train"], ctx["candidates"], SMALL_CFG["lam"]
    out = dict(kind="small", graph=graph, draw=draw, results={})
    # Exhaustive optimum: evaluate each set once, score both outcomes.
    opt = {o: {} for o in OUTCOMES}
    for k in SMALL_KS:
        for S in itertools.combinations(cands, k):
            counts = ev.evaluate(list(S))
            for o in OUTCOMES:
                f = metrics.parity_objective(counts[IDX[o]], ev.exposed, lam)
                opt[o][k] = max(opt[o].get(k, -np.inf), f)
    for o in OUTCOMES:
        greedy = seeding.greedy(ev, cands, max(SMALL_KS), lambda s, e: metrics.parity_objective(s, e, lam), o)
        res = {}
        for k in SMALL_KS:
            dp = greedy[:k]
            ls, passes = local_search(ev, cands, dp, o, lam)
            res[str(k)] = dict(opt=opt[o][k], dp=F(ev, dp, o, lam), ls=F(ev, ls, o, lam), passes=passes)
        out["results"][o] = res
    return out


def summary(ev, seeds, outcome, lam, best_frac=None):
    counts = ev.evaluate(list(seeds))[IDX[outcome]]
    r = metrics.rates(counts, ev.exposed)
    frac = metrics.total_saved(counts) / sum(ev.exposed.values())
    return dict(F=metrics.parity_objective(counts, ev.exposed, lam), frac=frac, r_H=r["H"], r_L=r["L"],
                gap=abs(r["H"] - r["L"]), seeds=list(seeds))


def sbm_task(draw, lam):
    ctx = setup(MU_LOW, MAXIMIN_CONFIG, draw=draw)
    tr, te, cands, g = ctx["train"], ctx["test"], ctx["candidates"], ctx["groups"]
    out = dict(kind="sbm", draw=draw, lam=lam, results={})
    for o in OUTCOMES:
        total = seeding.greedy(tr, cands, K_SBM, lambda s, e: metrics.total_saved(s), o)
        dp = seeding.greedy(tr, cands, K_SBM, lambda s, e: metrics.parity_objective(s, e, lam), o)
        ls, passes = local_search(tr, cands, dp, o, lam)
        res = {}
        for name, s in (("Total greedy", total), ("DP greedy", dp), ("Local search", ls)):
            res[name] = dict(train=summary(tr, s, o, lam), test=summary(te, s, o, lam),
                             n_low=int((g[s] == "L").sum()))
        res["passes"] = passes
        out["results"][o] = res
    return out


def task(kind, a, b):
    return small_task(a, b) if kind == "small" else sbm_task(a, b)


def fmt(c):
    m, h = c
    return f"{m:.3f} ± {h:.3f}" if np.isfinite(h) else f"{m:.3f}"


def report(rows):
    lines = ["# Parity: local search vs DP greedy\n",
             "## Small graphs: F_λ shortfall from the exhaustive optimum (training worlds, λ = 2)\n",
             "| graph | outcome | k | DP greedy shortfall | local search shortfall | DP optimal | LS optimal | swaps used |",
             "|---|---|---|---|---|---|---|---|"]
    small = [r for r in rows if r["kind"] == "small"]
    for graph in GRAPHS:
        for o in OUTCOMES:
            for k in SMALL_KS:
                rs = [r["results"][o][str(k)] for r in small if r["graph"] == graph]
                dp = [x["opt"] - x["dp"] for x in rs]
                ls = [x["opt"] - x["ls"] for x in rs]
                lines.append(f"| {graph} | {o} | {k} | {fmt(mean_ci(dp))} | {fmt(mean_ci(ls))} | "
                             f"{np.mean([d < 1e-9 for d in dp]):.0%} | {np.mean([d < 1e-9 for d in ls]):.0%} | "
                             f"{np.mean([x['passes'] for x in rs]):.1f} |")
    sbm = [r for r in rows if r["kind"] == "sbm"]
    n = len({r["draw"] for r in sbm})
    lines += ["", f"## 500-node SBM (μ_L = {MU_LOW}, k = {K_SBM}, {n} draws; test worlds unless noted)\n",
              "| λ | outcome | method | F_λ (train) | F_λ (test) | PoF | frac | r_H | r_L | gap | seeds in L |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMS_SBM:
        for o in OUTCOMES:
            sel = [r["results"][o] for r in sbm if r["lam"] == lam]
            for m in ("Total greedy", "DP greedy", "Local search"):
                v = lambda f: mean_ci([f(x) for x in sel])  # noqa: E731
                lines.append(" | ".join([
                    f"| {lam:g}", o, m, fmt(v(lambda x: x[m]["train"]["F"])), fmt(v(lambda x: x[m]["test"]["F"])),
                    fmt(v(lambda x: x["Total greedy"]["test"]["frac"] / x[m]["test"]["frac"])),
                    fmt(v(lambda x: x[m]["test"]["frac"])), fmt(v(lambda x: x[m]["test"]["r_H"])),
                    fmt(v(lambda x: x[m]["test"]["r_L"])), fmt(v(lambda x: x[m]["test"]["gap"])),
                    f"{np.mean([x[m]['n_low'] for x in sel]):.1f} |"]))
            lines.append(f"| {lam:g} | {o} | (swaps used by local search) | {np.mean([x['passes'] for x in sel]):.1f} | | | | | | | |")
    (FIGURES / f"{NAME}.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--small-draws", type=int, default=SMALL_DRAWS)
    ap.add_argument("--processes", type=int, default=None)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rows = json.loads((RESULTS / f"{NAME}.json").read_text())["rows"]
    else:
        tasks = [("small", g, d) for g in GRAPHS for d in range(args.small_draws)]
        tasks += [("sbm", d, lam) for d in range(args.draws) for lam in LAMS_SBM]
        rows = run_tasks(task, tasks, processes=args.processes)
        save_json(NAME, dict(rows=rows, small_cfg=SMALL_CFG, config=MAXIMIN_CONFIG))
    report(rows)


if __name__ == "__main__":
    main()
