"""Shared project infrastructure: loaders, draw-aware setup, CI helper."""

import math

import networkx as nx
import numpy as np
import pytest

from experiments import common
from experiments.runner import mean_ci, run_tasks
from fairblock import graphs


# --- Loaders ---

def test_from_labels_takes_component_and_renumbers():
    G = nx.DiGraph([("a", "b"), ("b", "a"), ("b", "c"), ("c", "c"), ("x", "y")])
    labels = {"a": "red", "b": "blue", "c": "red", "x": "red", "y": "red"}
    H, groups = graphs.from_labels(G, labels, low="red")
    assert sorted(H.nodes) == [0, 1, 2]           # a, b, c; x-y component dropped
    assert sorted(H.edges) == [(0, 1), (1, 2)]    # undirected, no duplicate, no self-loop
    assert groups.tolist() == ["L", "H", "L"]


def test_karate_club_groups():
    G, groups = graphs.karate_club()
    assert G.number_of_nodes() == 34 and set(G.nodes) == set(range(34))
    assert (groups == "L").sum() == 17 and (groups == "H").sum() == 17
    assert groups[0] == "H"  # node 0 is Mr. Hi; default low side is "Officer"
    _, flipped = graphs.karate_club(low="Mr. Hi")
    assert (flipped != groups).all()


@pytest.mark.skipif(not (graphs.DATA / "polblogs.gml").exists(), reason="polblogs not downloaded")
def test_polblogs_component():
    G, groups = graphs.load_polblogs()
    assert G.number_of_nodes() == 1222 and set(G.nodes) == set(range(1222))
    assert (groups == "L").sum() == 636  # conservative blogs in the largest component
    _, flipped = graphs.load_polblogs(low="liberal")
    assert (flipped != groups).all()


def test_sbm_probs_fix_mean_degree():
    for ratio in (0.02, 0.2, 1.0):
        p_in, p_out = graphs.sbm_probs(350, 150, ratio, 16.55)
        within = 350 * 349 / 2 + 150 * 149 / 2
        assert p_out == pytest.approx(ratio * p_in)
        assert 2 * (p_in * within + p_out * 350 * 150) / 500 == pytest.approx(16.55)
    # The exploratory network: ratio 0.2 gives back p_in = 0.05.
    deg = 2 * (0.05 * (350 * 349 / 2 + 150 * 149 / 2) + 0.01 * 350 * 150) / 500
    assert graphs.sbm_probs(350, 150, 0.2, deg) == pytest.approx((0.05, 0.01))


# --- Draws ---

SMALL = dict(common.CONFIG, R_train=5, R_test=5)


def test_draw_zero_is_the_exploratory_setup():
    assert common.draw_seeds(common.CONFIG, 0) == {k: common.CONFIG[k] for k in common.SEED_KEYS}


def test_draws_differ_and_are_reproducible():
    a, b, a2 = common.setup(0.3, SMALL, draw=1), common.setup(0.3, SMALL, draw=2), common.setup(0.3, SMALL, draw=1)
    assert sorted(a["G"].edges) != sorted(b["G"].edges)
    assert sorted(a["G"].edges) == sorted(a2["G"].edges)
    assert a["S_N"] == a2["S_N"] and np.array_equal(a["a"], a2["a"])


def test_setup_on_given_graph():
    G, groups = graphs.karate_club()
    ctx = common.setup(0.3, dict(SMALL, n_rumor=2, per_group=5), graph=(G, groups))
    assert ctx["G"] is G and len(ctx["candidates"]) == 10
    assert set(ctx["test"].exposed) == {"H", "L"}


# --- CI helper and runner ---

def test_mean_ci():
    mean, half = mean_ci([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert half == pytest.approx(4.303 * 1.0 / math.sqrt(3))
    assert math.isnan(mean_ci([5.0])[1])
    assert mean_ci([1.0, float("nan"), 3.0])[0] == pytest.approx(2.0)


def _add(x, y):
    return x + y


def test_run_tasks_keeps_order():
    tasks = [(i, 10 * i) for i in range(6)]
    assert run_tasks(_add, tasks, processes=1, progress=False) == [11 * i for i in range(6)]
    assert run_tasks(_add, tasks, processes=2, progress=False) == [11 * i for i in range(6)]


def test_rumor_in_low_fixes_rumor_placement():
    for n_low in (0, 3, 5):
        ctx = common.setup(0.3, dict(SMALL, rumor_in_low=n_low))
        assert len(ctx["S_N"]) == 5 and (ctx["groups"][ctx["S_N"]] == "L").sum() == n_low
    # Unset means uniform rumor seeds, exactly as before.
    assert common.setup(0.3, SMALL)["S_N"] == common.setup(0.3, dict(SMALL, rumor_in_low=None))["S_N"]


def test_aggregate_means_and_intervals():
    from experiments.runner import aggregate

    draws = [dict(x=1.0, rates={"H": 0.2, "c7": 1.0}, seeds=[1, 2], name="a", pts=[1, 2, 3]),
             dict(x=3.0, rates={"H": 0.4}, seeds=[3, 4], name="a", pts=[3, 4])]
    agg = aggregate(draws)
    assert agg["x"][0] == pytest.approx(2.0) and agg["x"][1] == pytest.approx(mean_ci([1.0, 3.0])[1])
    assert set(agg["rates"]) == {"H"}          # keys missing from a draw drop out
    assert "seeds" not in agg and agg["name"] == "a"
    assert [p[0] for p in agg["pts"]] == pytest.approx([2.0, 3.0])  # lists match up to the shortest


# --- Synthetic look-alikes (shielding experiment) ---

def _block_counts(G, groups):
    out = {"HH": 0, "LL": 0, "HL": 0}
    for u, v in G.edges:
        out["HL" if groups[u] != groups[v] else groups[u] * 2] += 1
    return out


def test_within_group_r_on_cliques():
    # Two 5-cliques joined by one edge: within-group degree 4 everywhere, so R = p * 3.
    G = nx.disjoint_union(nx.complete_graph(5), nx.complete_graph(5))
    G.add_edge(0, 5)
    groups = np.array(["H"] * 5 + ["L"] * 5)
    assert graphs.within_group_r(G, groups, 0.1) == pytest.approx({"H": 0.3, "L": 0.3})
    within, cross = graphs.group_degrees(G, groups)
    assert within.tolist() == [4] * 10 and cross.sum() == 2


def test_rewire_keeps_degrees_and_blocks():
    G, groups = graphs.two_group_sbm(60, 40, 0.2, 0.05, seed=3)
    R, g2 = graphs.rewire_within_blocks(G, groups, seed=4)
    assert dict(R.degree()) == dict(G.degree())
    assert graphs.group_degrees(R, g2)[1].tolist() == graphs.group_degrees(G, groups)[1].tolist()
    assert _block_counts(R, g2) == _block_counts(G, groups)
    assert set(map(frozenset, R.edges)) != set(map(frozenset, G.edges))  # it did rewire
    assert nx.number_of_selfloops(R) == 0


def test_look_alikes_match_blocks_on_average():
    G, groups = graphs.two_group_sbm(80, 40, 0.15, 0.03, seed=5)
    target = _block_counts(G, groups)
    for make in (graphs.block_matched_sbm, graphs.degree_corrected_sbm):
        counts = [_block_counts(*make(G, groups, seed=s)) for s in range(20)]
        for key in target:
            assert np.mean([c[key] for c in counts]) == pytest.approx(target[key], rel=0.05), (make.__name__, key)
    # The degree-corrected version also keeps each node's expected degree.
    deg = np.array([d for _, d in sorted(G.degree())])
    mean_deg = np.mean([[d for _, d in sorted(graphs.degree_corrected_sbm(G, groups, seed=s)[0].degree())] for s in range(40)], axis=0)
    assert np.corrcoef(deg, mean_deg)[0, 1] > 0.9
