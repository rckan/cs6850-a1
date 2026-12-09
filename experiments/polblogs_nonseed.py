"""Political Blogs: split L's rate into its truth seeds' own share and the rest.

Same split as experiments/nonseed_rates.py (report Section "Whose conversions?"),
applied to the seed sets saved by polblogs_core.py. Each draw is rebuilt with
polblogs_core's exact setup (same network, config, draws), so the seeds' exposure
probabilities are the ones its rates were measured on.

Run (after python -m experiments.polblogs_core, which writes results/polblogs_core.json):
      python -m experiments.polblogs_nonseed [--processes 8]
Writes figures/polblogs_nonseed.md.
"""

import argparse
import json

import numpy as np

from experiments.common import FIGURES, OUTCOMES, RESULTS, setup
from experiments.nonseed_rates import seed_share
from experiments.polblogs_core import CFG, LOW_SIDES, METHODS, MU_LOW, NAME as CORE
from experiments.runner import mean_ci, run_tasks
from fairblock import graphs

NAME = "polblogs_nonseed"


def one_task(low, draw, results):
    G, groups = graphs.load_polblogs(low=low)
    ctx = setup(MU_LOW, CFG, draw=draw, graph=(G, groups))
    out = []
    for o in OUTCOMES:
        for m in METHODS:
            r = results[o][m]
            own = seed_share(ctx, r["seeds"], "L")
            out.append(dict(low=low, draw=draw, outcome=o, method=m, r_L=r["rates"]["L"], own=own,
                            nonseed=r["rates"]["L"] - own, E_L=ctx["test"].exposed["L"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=None)
    args = ap.parse_args()
    rows = json.loads((RESULTS / f"{CORE}.json").read_text())["rows"]
    tasks = [(r["low"], r["draw"], r["results"]) for r in rows]
    out = [x for chunk in run_tasks(one_task, tasks, processes=args.processes) for x in chunk]

    def fmt(c):
        m, h = c
        return f"{m:.3f} ± {h:.3f}" if np.isfinite(h) else f"{m:.3f}"

    tg = {(x["low"], x["outcome"], x["draw"]): x["nonseed"] for x in out if x["method"] == "Total greedy"}
    lines = ["# Political Blogs: L's rate split into the seeds' own share and the rest\n",
             "Means ± 95% CI over draws. Δ non-seed is paired against total greedy on the same draw.\n",
             "| L side | outcome | method | E_L | r_L | seeds' own share | non-seed r_L | Δ non-seed vs total greedy |",
             "|---|---|---|---|---|---|---|---|"]
    for low in LOW_SIDES:
        for o in OUTCOMES:
            for m in METHODS:
                xs = [x for x in out if x["low"] == low and x["outcome"] == o and x["method"] == m]
                if not xs:
                    continue
                d = [x["nonseed"] - tg[(low, o, x["draw"])] for x in xs]
                lines.append(f"| {low} | {o} | {m} | {np.mean([x['E_L'] for x in xs]):.0f} | "
                             f"{fmt(mean_ci([x['r_L'] for x in xs]))} | {fmt(mean_ci([x['own'] for x in xs]))} | "
                             f"{fmt(mean_ci([x['nonseed'] for x in xs]))} | {fmt(mean_ci(d))} |")
    (FIGURES / f"{NAME}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote figures/{NAME}.md")


if __name__ == "__main__":
    main()
