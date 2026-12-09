"""Numerical checks of Propositions 3, 4 and 5 (docs/propositions.md)."""

import numpy as np
import pytest


def F(r, w, lam):
    return float(np.dot(w, r) - lam * (r.max() - r.min()))


@pytest.mark.parametrize("C", [2, 3, 5])
def test_prop3_strictly_increasing_below_min_weight(C):
    rng = np.random.default_rng(C)
    for _ in range(3000):
        w = rng.dirichlet(np.ones(C))
        lam = rng.uniform(0, 0.999) * w.min()
        r = rng.uniform(0, 1, C)
        d = rng.uniform(0, 0.2, C) * (rng.random(C) < 0.6)
        if not d.any():
            continue
        assert F(r + d, w, lam) > F(r, w, lam)


def test_prop3_counterexample_above_a_weight():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        C = rng.integers(2, 6)
        w = rng.dirichlet(np.ones(C))
        g = rng.integers(C)
        lam = w[g] * rng.uniform(1.001, 3)
        rho, delta = rng.uniform(0, 0.8), rng.uniform(0.01, 0.2)
        r = np.full(C, rho)
        r2 = r.copy()
        r2[g] += delta
        assert F(r2, w, lam) < F(r, w, lam)  # r2 dominates r but scores lower


def test_prop4_threshold():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        EH, EL = rng.uniform(10, 200, 2)
        bL = rng.uniform(0.5, 5)
        bH = bL * rng.uniform(1.01, 30)
        wH, wL = EH / (EH + EL), EL / (EH + EL)
        k = min(EH / bH, EL / bL) * rng.uniform(0.1, 0.99)  # no rate reaches 1
        lam_star = wH * wL * (bH - bL) / (bH * wL + bL * wH)
        s = np.linspace(0, k, 20001)
        rH, rL = bH * (k - s) / EH, bL * s / EL
        s_eq = k * (bH / EH) / (bH / EH + bL / EL)
        for lam, want in ((0.9 * lam_star, 0.0), (1.1 * lam_star, s_eq)):
            Fs = wH * rH + wL * rL - lam * np.abs(rH - rL)
            assert abs(s[Fs.argmax()] - want) <= k / 1000


def test_prop5_diversity_constraints():
    """Prop. 5 (node-count shares nu, Tsang et al.): the DC optimum puts k nu_L seeds
    in L, r_H / r_L = rho nu_H w_L / (nu_L w_H), PoF_DC = 1 / (nu_H + nu_L / rho)
    <= 1 / nu_H, and PoF_DC <= PoF_maximin iff nu_L <= s* = rho w_L / (w_H + rho w_L)."""
    rng = np.random.default_rng(55)
    above = 0
    for _ in range(2000):
        EH, EL = rng.uniform(10, 200, 2)
        bL = rng.uniform(0.5, 5)
        bH = bL * rng.uniform(1.0, 30)
        wH, wL = EH / (EH + EL), EL / (EH + EL)
        nuL = rng.uniform(0.05, 0.95)
        nuH = 1 - nuL
        k = min(EH / bH, EL / bL) * rng.uniform(0.1, 0.99)
        s = np.linspace(0, k, 20001)  # seeds in L
        step = k / 20000
        total = bH * (k - s) + bL * s
        # Each group at least the rate of its own node-count share used alone: k_g >= k nu_g.
        feasible = (s >= k * nuL - step) & (k - s >= k * nuH - step)
        i = np.flatnonzero(feasible)[np.argmax(total[feasible])]
        assert abs(s[i] - k * nuL) <= k / 1000
        rH, rL = bH * (k - s[i]) / EH, bL * s[i] / EL
        rho = bH / bL
        assert rH / rL == pytest.approx(rho * nuH * wL / (nuL * wH), rel=1e-2)
        pof_dc = (bH * k) / total[i]
        exact = 1 / (nuH + nuL / rho)
        assert pof_dc == pytest.approx(exact, rel=1e-3)
        assert 1 - 1e-9 <= exact <= 1 / nuH + 1e-9
        pof_mm, s_star = wH + rho * wL, rho * wL / (wH + rho * wL)
        assert (exact <= pof_mm + 1e-12) == (nuL <= s_star + 1e-12)
        above += exact > pof_mm
    assert above > 0  # DC really can cost more than maximin


def test_prop5_exposure_shares():
    """Prop. 5, special case nu = w (shares by exposure): k w_L seeds in L,
    r_H / r_L = beta_H / beta_L, and 1 <= PoF_DC <= min(1 / w_H, PoF_maximin)."""
    rng = np.random.default_rng(5)
    for _ in range(2000):
        EH, EL = rng.uniform(10, 200, 2)
        bL = rng.uniform(0.5, 5)
        bH = bL * rng.uniform(1.0, 30)
        wH, wL = EH / (EH + EL), EL / (EH + EL)
        k = min(EH / bH, EL / bL) * rng.uniform(0.1, 0.99)
        s = np.linspace(0, k, 20001)  # seeds in L
        total = bH * (k - s) + bL * s
        feasible = s >= k * wL - 1e-12  # L gets at least what its proportional budget gets it
        i = np.flatnonzero(feasible)[np.argmax(total[feasible])]
        assert abs(s[i] - k * wL) <= k / 1000
        rH, rL = bH * (k - s[i]) / EH, bL * s[i] / EL
        rho = bH / bL
        assert rH / rL == pytest.approx(rho, rel=1e-2)
        pof_dc = (bH * k) / total[i]
        assert pof_dc == pytest.approx(1 / (wH + wL / rho), rel=1e-3)
        assert 1 - 1e-9 <= pof_dc <= 1 / wH + 1e-9
        assert pof_dc <= wH + rho * wL + 1e-9  # maximin's PoF (Claim 1 with yields)
