"""Diversity constraints and ceiling-model closed forms (roadmap goal 3).
Welfare is tested in tests/test_welfare.py."""

import numpy as np
import pytest

from fairblock import ceiling, metrics, seeding
from fairblock.graphs import two_group_sbm
from fairblock.model import BlockingEvaluator, sample_worlds

SAVED = {"H": 30.0, "L": 5.0}
EXPOSED = {"H": 60.0, "L": 20.0}


def test_dc_shortfall_and_score():
    targets = {"H": 0.4, "L": 0.35}
    assert metrics.dc_shortfall(SAVED, EXPOSED, targets) == pytest.approx(0.10)
    assert metrics.dc_score(SAVED, EXPOSED, targets) == (pytest.approx(-0.10), 35.0)
    assert metrics.dc_shortfall(SAVED, EXPOSED, {"H": 0.5, "L": 0.25}) == 0.0


def test_dc_greedy_meets_its_targets_on_small_sbm():
    G, groups = two_group_sbm(30, 15, 0.3, 0.05, seed=0)
    a = {"H": 0.9, "L": 0.3}
    S_N = [0, 35]
    ev = BlockingEvaluator(sample_worlds(G, groups, 0.3, a, 30, seed=1), groups, S_N)
    cands = [v for v in G.nodes if v not in S_N]
    seeds, targets = seeding.dc_greedy(ev, G, groups, cands, 3, "converted")
    assert len(seeds) == 3 and not set(seeds) & set(S_N)
    counts = ev.evaluate(seeds)[1]
    assert metrics.dc_shortfall(counts, ev.exposed, targets) <= 1e-9
    _, shares, _ = seeding.dc_targets(ev, G, groups, cands, 3, "converted")
    assert shares == {"H": 2, "L": 1}


# --- Ceiling model ---

W = {"H": 0.75, "L": 0.25}
A = {"H": 0.8, "L": 0.3}


def test_maximin_allocation_equalizes_rates():
    # k_g ~ w_g / a_g gives equal rates, and the PoF is w_H + q w_L.
    mm = ceiling.maximin_allocation(W, A)
    assert ceiling.pof(W, A, mm) == pytest.approx(W["H"] + A["H"] / A["L"] * W["L"])
    assert ceiling.worst_ratio(W, A, mm) == pytest.approx(1.0)


def test_dc_between_total_and_maximin():
    nu = {"H": 0.7, "L": 0.3}
    dc = ceiling.dc_allocation(W, A, nu)
    assert dc == pytest.approx(nu)  # H gets the rest = its own share
    p_dc = ceiling.pof(W, A, dc)
    assert p_dc == pytest.approx(1 / (1 - nu["L"] * (1 - A["L"] / A["H"])))
    assert 1.0 <= p_dc <= ceiling.pof(W, A, ceiling.maximin_allocation(W, A))
