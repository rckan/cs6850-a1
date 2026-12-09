"""Closed forms in the ceiling model (exploratory paper, final report Section 2).

Each seed in group g converts b * a_g nodes of g only, so below saturation
r_g = b a_g k_g / E_g. Everything here is per unit of budget (b and k cancel in
prices of fairness and rate ratios) and assumes no group saturates.

w[g] = E_g / E (exposure share), a[g] = mean acceptance, nu[g] = n_g / n (size share).
"""


def total(w, a, share):
    """Converted per seed, in units of b: sum_g a_g share_g."""
    return sum(a[g] * share[g] for g in a)


def rates(w, a, share):
    """Per-group rates up to the common factor b k / E: a_g share_g / w_g."""
    return {g: a[g] * share[g] / w[g] for g in a}


def pof(w, a, share):
    """Best total (all seeds in the most receptive group) over the total of `share`."""
    return max(a.values()) / total(w, a, share)


def maximin_allocation(w, a):
    """k_g proportional to E_g / a_g: equal rates."""
    x = {g: w[g] / a[g] for g in a}
    s = sum(x.values())
    return {g: x[g] / s for g in a}


def dc_allocation(w, a, nu):
    """Diversity constraints: every group gets at least its size share nu_g of seeds
    (seeded inside itself, that is what it could reach alone); the rest goes to the
    most receptive group, which is optimal because yields are linear."""
    best = max(a, key=lambda g: (a[g], g))
    share = dict(nu)
    share[best] = 1 - sum(nu[g] for g in a if g != best)
    return share


def worst_ratio(w, a, share):
    """min_g r_g / max_g r_g under an allocation (1 = equal rates)."""
    r = rates(w, a, share)
    return min(r.values()) / max(r.values())
