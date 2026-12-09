"""Numerical checks of Propositions 3 and 4 (docs/propositions.md)."""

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
