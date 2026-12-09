import math

import pytest

from fairblock import metrics

EXPOSED = {"H": 60.0, "L": 20.0}
SAVED = {"H": 30.0, "L": 5.0}  # rates 0.5 and 0.25


def test_welfare_formulas():
    assert metrics.welfare(SAVED, EXPOSED, 1) == metrics.total_saved(SAVED)
    assert metrics.welfare(SAVED, EXPOSED, 0) == pytest.approx(60 * math.log(0.5) + 20 * math.log(0.25))
    assert metrics.welfare(SAVED, EXPOSED, 0.5) == pytest.approx((60 * 0.5 ** 0.5 + 20 * 0.25 ** 0.5) / 0.5)
    assert metrics.welfare(SAVED, EXPOSED, -2) == pytest.approx((60 * 0.5 ** -2 + 20 * 0.25 ** -2) / -2)
    with pytest.raises(ValueError):
        metrics.welfare(SAVED, EXPOSED, 1.5)


def test_welfare_zero_rate():
    zero = {"H": 30.0, "L": 0.0}
    assert metrics.welfare(zero, EXPOSED, 0) == -math.inf
    assert metrics.welfare(zero, EXPOSED, -1) == -math.inf
    assert metrics.welfare(zero, EXPOSED, 0.5) == pytest.approx(60 * 0.5 ** 0.5 / 0.5)
    # An uninfected group has no rate and is ignored.
    assert metrics.welfare({"H": 30.0, "L": 0.0}, {"H": 60.0, "L": 0.0}, -1) == pytest.approx(60 * 0.5 ** -1 / -1)


@pytest.mark.parametrize("alpha", [1, 0.5, 0, -1, -4])
def test_welfare_increasing_in_each_group(alpha):
    # Strictly increasing in every group's saved count (this is what makes
    # every W_alpha maximizer Pareto-optimal).
    base = metrics.welfare(SAVED, EXPOSED, alpha)
    for g in SAVED:
        more = dict(SAVED, **{g: SAVED[g] + 1})
        assert metrics.welfare(more, EXPOSED, alpha) > base


def test_welfare_interpolates_total_and_maximin():
    # A: higher total, lower worst rate. B: lower total, higher worst rate.
    a = {"H": 54.0, "L": 4.0}   # rates 0.9, 0.2; total 58
    b = {"H": 30.0, "L": 6.0}   # rates 0.5, 0.3; total 36
    assert metrics.welfare(a, EXPOSED, 1) > metrics.welfare(b, EXPOSED, 1)
    assert metrics.welfare(a, EXPOSED, -30) < metrics.welfare(b, EXPOSED, -30)


def test_welfare_score():
    # alpha > 0 ranks exactly as welfare.
    assert metrics.welfare_score(SAVED, EXPOSED, 0.5) == (0, metrics.welfare(SAVED, EXPOSED, 0.5))
    # alpha <= 0: more groups with a positive rate wins first, then welfare.
    one = metrics.welfare_score({"H": 50.0, "L": 0.0}, EXPOSED, -1)
    two = metrics.welfare_score({"H": 1.0, "L": 0.1}, EXPOSED, -1)
    assert two > one
    assert metrics.welfare_score(SAVED, EXPOSED, -1) == (2, metrics.welfare(SAVED, EXPOSED, -1))
    assert metrics.welfare_score({"H": 0.0, "L": 0.0}, EXPOSED, 0) == (0, 0.0)
