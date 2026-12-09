"""Exact checks of the submodularity propositions (docs/propositions.md) on the
real simulator, fairblock.model.simulate.

Each gadget is small enough to enumerate every world: every live-edge pattern
and every acceptance coin, weighted by its probability. Expected counts are
then exact, not Monte Carlo estimates.
"""

import itertools
import random

import pytest

from fairblock.model import RUMOR, TRUTH, World, simulate


def exact_counts(n, edges, p, accept, S_N, S_P):
    """Exact expected (saved, converted) over all worlds.

    edges: undirected (u, v) pairs, each direction live independently with prob p.
    accept: per-node acceptance probability.
    """
    directed = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
    uncertain = [v for v in range(n) if 0 < accept[v] < 1]
    saved = converted = 0.0
    for live in itertools.product((0, 1), repeat=len(directed)):
        p_live = 1.0
        for bit in live:
            p_live *= p if bit else 1 - p
        if p_live == 0:
            continue
        live_out = [[] for _ in range(n)]
        for (u, v), bit in zip(directed, live):
            if bit:
                live_out[u].append(v)
        for coins in itertools.product((0, 1), repeat=len(uncertain)):
            acc = [accept[v] >= 1 for v in range(n)]
            p_w = p_live
            for v, c in zip(uncertain, coins):
                acc[v] = bool(c)
                p_w *= accept[v] if c else 1 - accept[v]
            w = World(live_out, acc)
            base = simulate(w, S_N, []) == RUMOR
            state = simulate(w, S_N, S_P)
            for v in range(n):
                if v in S_N or not base[v]:
                    continue
                if state[v] != RUMOR:
                    saved += p_w
                    if state[v] == TRUTH:
                        converted += p_w
    return saved, converted


# Gadget 1 (saved): K rumor seeds, each adjacent to both x and y; target v
# adjacent to x and y. Nodes: x=0, y=1, v=2, rumor seeds 3..K+2.

def g1(a_v, p, S_P, K=1):
    n = 3 + K
    edges = [(0, 2), (1, 2)] + [(3 + i, 0) for i in range(K)] + [(3 + i, 1) for i in range(K)]
    accept = [1.0, 1.0, a_v] + [1.0] * K
    return exact_counts(n, edges, p, accept, list(range(3, n)), S_P)


def g1_margin(a_v, p, K):
    """(f({x,y}) - f({x})) - (f({y}) - f({})) for saved; > 0 means not submodular."""
    f = lambda S: g1(a_v, p, S, K)[0]  # noqa: E731
    return (f([0, 1]) - f([0])) - (f([1]) - f([]))


@pytest.mark.parametrize("a_v", [0.0, 0.2, 0.4, 0.5, 0.6, 1.0])
def test_gadget1_values_p1(a_v):
    # Closed forms at p = 1, K = 1: f({}) = 0, f({x}) = f({y}) = 1 + a_v, f({x, y}) = 3.
    assert g1(a_v, 1.0, [])[0] == pytest.approx(0)
    assert g1(a_v, 1.0, [0])[0] == pytest.approx(1 + a_v)
    assert g1(a_v, 1.0, [1])[0] == pytest.approx(1 + a_v)
    assert g1(a_v, 1.0, [0, 1])[0] == pytest.approx(3)


@pytest.mark.parametrize("K", [1, 2, 3])
@pytest.mark.parametrize("p", [0.08, 0.3, 0.6, 0.9, 1.0])
@pytest.mark.parametrize("a_v", [0.0, 0.3, 0.5, 1.0])
def test_gadget1_margin_closed_form(a_v, p, K):
    """Proposition 2: margin = q p^2 (3q - 2 - 2 a_v) with q = 1 - (1 - p)^K."""
    q = 1 - (1 - p) ** K
    assert g1_margin(a_v, p, K) == pytest.approx(q * p**2 * (3 * q - 2 - 2 * a_v), abs=1e-9)


# Gadget 2 (converted): rumor n=0 reaches v=5 in 3 steps along two paths
# 0-1-3-5 and 0-2-4-5 whose middle nodes 3, 4 reject; truth seed t=6 reaches v
# in 4 steps along 6-7-8-9-5 (all accepting).
G2 = dict(n=10, edges=[(0, 1), (1, 3), (3, 5), (0, 2), (2, 4), (4, 5), (6, 7), (7, 8), (8, 9), (9, 5)])


def g2(a_wall, S_P):
    accept = [1.0] * 10
    accept[3] = accept[4] = a_wall
    return exact_counts(G2["n"], G2["edges"], 1.0, accept, [0], S_P)


def test_gadget2_converted_not_submodular():
    t, r1, r2 = 6, 1, 2
    conv = lambda S: g2(0.0, S)[1]  # noqa: E731
    assert conv([t, r1, r2]) - conv([t, r1]) > conv([t, r2]) - conv([t]) + 1e-12


def test_gadget2_needs_rejection():
    # With accepting walls the same sets satisfy diminishing returns.
    t, r1, r2 = 6, 1, 2
    for out in (0, 1):
        f = lambda S: g2(1.0, S)[out]  # noqa: E731
        assert f([t, r1, r2]) - f([t, r1]) <= f([t, r2]) - f([t]) + 1e-12


def random_instance(rng, n=6, m=7):
    edges = set()
    while len(edges) < m:
        u, v = rng.sample(range(n), 2)
        edges.add((min(u, v), max(u, v)))
    return sorted(edges)


@pytest.mark.parametrize("seed", range(25))
def test_all_accept_is_monotone_submodular(seed):
    """Proposition 1: with a = 1 everywhere, saved = converted, and both are
    monotone and submodular in S_P (checked exactly on random small graphs)."""
    rng = random.Random(seed)
    n = 6
    edges = random_instance(rng, n)
    p = rng.choice([0.5, 0.7, 1.0])
    accept = [1.0] * n
    S_N = [0]
    cands = list(range(1, n))
    f = {}
    for r in range(len(cands) + 1):
        for S in itertools.combinations(cands, r):
            f[S] = exact_counts(n, edges, p, accept, S_N, list(S))
    for S, (s, c) in f.items():
        assert s == pytest.approx(c)  # saved = converted when everyone accepts
    for A in f:
        for B in f:
            if not set(A) <= set(B):
                continue
            assert f[B][0] >= f[A][0] - 1e-12  # monotone
            for x in cands:
                if x in B:
                    continue
                Ax, Bx = tuple(sorted(A + (x,))), tuple(sorted(B + (x,)))
                assert f[Bx][0] - f[B][0] <= f[Ax][0] - f[A][0] + 1e-12  # submodular


@pytest.mark.parametrize("seed", range(300))
def test_monotone_with_rejection_per_world(seed):
    """Saved and converted stay monotone in S_P with rejection, in every single
    world (so also in expectation). Random graph, live edges and acceptance coins."""
    rng = random.Random(1000 + seed)
    n = 7
    edges = random_instance(rng, n, m=rng.randint(6, 12))
    live_out = [[] for _ in range(n)]
    for u, v in edges:
        if rng.random() < 0.7:
            live_out[u].append(v)
        if rng.random() < 0.7:
            live_out[v].append(u)
    w = World(live_out, [rng.random() < 0.5 for _ in range(n)])
    S_N = [0]
    base = simulate(w, S_N, []) == RUMOR
    cands = list(range(1, n))

    def counts(S):
        st = simulate(w, S_N, list(S))
        saved = [v for v in cands if base[v] and st[v] != RUMOR]
        return len(saved), sum(st[v] == TRUTH for v in saved)

    f = {S: counts(S) for r in range(len(cands) + 1) for S in itertools.combinations(cands, r)}
    for S, val in f.items():
        for x in cands:
            if x not in S:
                bigger = f[tuple(sorted(S + (x,)))]
                assert bigger[0] >= val[0] and bigger[1] >= val[1]


@pytest.mark.skipif(not __import__("os").environ.get("RUN_SLOW"), reason="enumerates 2^20 worlds (~3 min); set RUN_SLOW=1")
def test_gadget2_margin_is_p10_per_world():
    """Paper's Proposition 3(b): in every world, the converted margin is 1 iff the ten
    edges on the three paths are live, else 0; so its expectation is p^10 for every p."""
    n, edges = G2["n"], G2["edges"]
    directed = edges + [(v, u) for u, v in edges]
    path = {(0, 1), (1, 3), (3, 5), (0, 2), (2, 4), (4, 5), (6, 7), (7, 8), (8, 9), (9, 5)}
    acc = [True] * n
    acc[3] = acc[4] = False
    for live in itertools.product((0, 1), repeat=len(directed)):
        lo = [[] for _ in range(n)]
        for (u, v), b in zip(directed, live):
            if b:
                lo[u].append(v)
        w = World(lo, acc)
        base = simulate(w, [0], []) == RUMOR

        def conv(S):
            st = simulate(w, [0], S)
            return sum(1 for x in range(1, n) if base[x] and st[x] == TRUTH)

        margin = (conv([6, 1, 2]) - conv([6, 1])) - (conv([6, 2]) - conv([6]))
        assert margin == (1 if all(b for e, b in zip(directed, live) if e in path) else 0)
