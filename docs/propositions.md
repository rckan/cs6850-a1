# Propositions for the final report (draft)

> **Numbering in the final paper (`final.tex`, Section "Theory") differs from this file**, which keeps
> the original working names used by the tests and commit messages:
>
> | This file | Paper |
> |---|---|
> | 1 (full acceptance) | Proposition 1 |
> | R (monotonicity) | Proposition 2 |
> | 2 and 2′ (rejection breaks submodularity, saved / converted) | Proposition 3 (a) / (b) |
> | 3 (Pareto optimality) | Proposition 4 |
> | 4 (all-or-nothing parity) | Proposition 5 |
> | 5 (diversity constraints) | Proposition 6 |
>
> The paper numbers them automatically (`\proplabel` / `\ref{prop:...}`).

Drafted overnight Dec 8–9 by Claude for Rachel to review. Every claim is
either proved here or marked as checked numerically. Exact checks live in
`tests/test_propositions.py` (they enumerate every world of small gadgets with
the real simulator, `fairblock.model.simulate`). Welfare checks are in
`tests/test_welfare.py`.

Status per result:

| # | Result | Proof | Machine check |
|---|---|---|---|
| 1 | Everyone accepts ⇒ saved = converted, monotone submodular | full proof below | exact, 25 random graphs |
| 2 | Rejection breaks submodularity of saved at every p: the gadget with K rumor seeds violates it for large enough K iff its target has a_v < 1/2 | full proof (closed form) | exact closed form, K = 1, 2, 3, five p values |
| 2′ | Rejection breaks submodularity of converted | worked example at p = 1, continuity for p near 1 | exact |
| R | With rejection, saved and converted stay monotone | full proof (induction on time) | exhaustive per world, 300 random worlds |
| 3 | F_λ maximizers are Pareto-optimal iff λ < min_c w_c; welfare maximizers always are | full proof | random checks (`test_pareto_ceiling.py`) |
| 4 | Ceiling model: F_λ is all-or-nothing in λ (threshold λ*), welfare is continuous | full proof | brute force over splits, 2000 random instances |
| 5 | Ceiling model: diversity constraints (Tsang et al.'s node-count shares ν_g) put k ν_L seeds in L; PoF_DC = 1/(ν_H + ν_L/ρ) ≤ 1/ν_H, and DC costs no more than maximin iff ν_L ≤ maximin's share of L seeds. With exposure shares (ν = w): r_H/r_L = ρ and PoF_DC ≤ min(1/w_H, PoF_maximin) | full proof | brute force over splits, 2000 + 2000 random instances |

What is **not** repeated from the exploratory paper: the F_λ decomposition
(F = (w_H − λ) r_H + (w_L + λ) r_L when H leads) and the ceiling-model welfare
allocation k_g ∝ n_g a_g^{α/(1−α)} are already there; 3 and 4 build on them.

## Setting

One world fixes the live directed edges and every node's acceptance coin. Time
is discrete; seeds are active at step 0; at each step, every node newly
activated in the previous step tries its live out-edges. An inactive node
reached by truth takes the truth if it accepts; one reached by the rumor (and
not taking the truth that step) takes the rumor. Truth wins ties when the
node accepts. A node that rejects the truth stays inactive and can still be
reached by the rumor later. Exposed, saved and converted are as in the paper
(seeds in S_P count as saved and converted when exposed).

Write d(A, v) for the length of a shortest live directed path from a node of
A to v in the world (∞ if none), ignoring node states.

## Proposition 1 (everyone accepts)

*If a_v = 1 for every node, then in every world a node v ∉ S_N ends in the
truth state iff d(S_P, v) < ∞ and d(S_P, v) ≤ d(S_N, v), and in the rumor
state iff d(S_N, v) < d(S_P, v). Hence an exposed node is saved iff it is converted, and
the expected number saved is a monotone submodular function of S_P.*

**Lemma.** With a ≡ 1, a node v becomes active at step t = min(d(S_P, v),
d(S_N, v)), in the truth state if d(S_P, v) ≤ d(S_N, v) and in the rumor state
otherwise.

*Proof of the lemma.* Induction on t. At t = 0 the active nodes are the seeds,
with the right states (S_P and S_N are disjoint). Suppose the claim holds for
all steps before t, and let v have min(d_P, d_N) = t, writing d_P = d(S_P, v),
d_N = d(S_N, v). By induction v is inactive before step t.

- If d_P = t ≤ d_N: the node u before v on a shortest truth path has
  d(S_P, u) = t − 1 and d(S_N, u) ≥ d_N − 1 ≥ t − 1, so by induction u became
  truth at step t − 1 and is in the truth front. Its edge to v is live, so
  truth reaches v at step t; v accepts and truth wins ties, so v takes the truth.
- If d_N = t < d_P: the node u before v on a shortest rumor path has
  d(S_N, u) = t − 1 and d(S_P, u) ≥ d_P − 1 > t − 1, so u became rumor at step
  t − 1 and the rumor reaches v at step t. Truth reaches v at step t only from a
  node that became truth at step t − 1, i.e. (by induction) one at truth
  distance t − 1, which would give d_P ≤ t. So only the rumor arrives.

Finally, no node with min(d_P, d_N) > t is reached at step t: the fronts at step
t − 1 consist of nodes at distance t − 1 from their seed set, so anything they
reach is at distance ≤ t. ∎

*Proof of Proposition 1.* An exposed node v has d_N < ∞ (exposure is
d(S_N, v) < ∞, a property of the world alone). By the lemma it is not rumor iff
d_P ≤ d_N, and then it is truth, so saved = converted. Write
d_P = min_{s ∈ S_P} d(s, v): v is saved iff some s ∈ S_P has d(s, v) ≤ d_N(v).
The thresholds d_N(v) do not depend on S_P, so in each world the saved count is
a coverage function (v is covered by every s within d_N(v) of it), which is
monotone and submodular. A nonnegative combination over worlds keeps both
properties. ∎

This is the standard reason greedy has a 1 − 1/e guarantee for blocking under
COICM, as FWRRS uses. **The point for us is where it breaks:** with rejection,
a truth node cannot pass the truth through a rejecting node, and a rejecting
node can be saved only by *shielding*, i.e. by blocking every rumor path into
it. Coverage is an OR over seeds; shielding is an AND.

## Proposition 2 (rejection breaks submodularity of saved, at every p)

**Gadget.** K rumor seeds n_1..n_K, each adjacent to x and y; one more node v
adjacent to x and y, with acceptance a_v; x, y accept. Candidate truth seeds:
x and y. Let q = 1 − (1 − p)^K, the probability that some rumor seed has a live
edge to x (same for y).

*Claim.* With f the expected number saved,

  [f({x, y}) − f({x})] − [f({y}) − f(∅)] = q p² (3q − 2 − 2 a_v).

So f violates diminishing returns iff a_v < (3q − 2)/2. For every p ∈ (0, 1]
and every a_v < 1/2, taking K large enough that (1 − p)^K < (1 − 2a_v)/3 gives a
violation. (At the experiments' p = 0.08 and a_v = 0, K = 14 suffices.)

*Proof.* Let A_x (A_y) be the event that some rumor seed's edge to x (y) is live,
each with probability q; let e1, e2, e3, e4 be the events that x→v, v→x, y→v,
v→y are live (probability p each); let C be v's acceptance coin. All are
independent; edges into rumor seeds are irrelevant.

- Exposure with no truth seeds: x iff A_x ∨ (A_y e3 e2); y iff A_y ∨ (A_x e1 e4);
  v iff A_x e1 ∨ A_y e3, so P(v exposed) = 2qp − q²p².
- f(∅) = 0, and f({x, y}) = P(x exp) + P(y exp) + P(v exp), since with both x
  and y truth, the rumor has no path to v.
- f({x}): x is saved iff exposed. The rumor reaches y iff A_y (its only other
  route runs through v, which the rumor can reach only through y), so y is
  saved iff A_x e1 e4 ¬A_y, probability q p² (1 − q). Truth from x reaches v at
  step 1 iff e1; the rumor can reach v only at step 2, via A_y e3. So v is saved
  iff it is exposed and either (e1 ∧ C) or ¬(A_y e3): probability
  P(A_x e1 ¬(A_y e3)) + a_v P(A_y e3 e1) = qp(1 − qp) + a_v q p².
- f({y}) is symmetric.

Subtracting, the margin is
(2qp − q²p²) − 2[q p²(1 − q) + qp(1 − qp) + a_v q p²] = q p² (3q − 2 − 2a_v). ∎

**Checked:** the closed form matches exact enumeration with the simulator for
K ∈ {1, 2, 3}, p ∈ {0.08, 0.3, 0.6, 0.9, 1}, a_v ∈ {0, 0.3, 0.5, 1} (to 1e-9).

**Meaning.** Low-acceptance nodes are exactly the ones that make the objective
non-submodular. In our SBM, L's acceptances are drawn around μ_L = 0.3, so most
of L is below the 1/2 threshold, while H (μ_H = 0.8) is above it. Greedy loses
its guarantee *because of* the group the fairness constraint is meant to help.
(Caveat: the threshold 1/2 is for this gadget; other gadgets may need a
different one, so "a_v < 1/2 somewhere" is sufficient, not necessary, for some
graph to violate submodularity.)

## Proposition 2′ (converted) — worked example

Rumor seed n reaches v in 3 steps along n–r1–s1–v and n–r2–s2–v; truth
candidate t reaches v in 4 steps along t–u1–u2–u3–v. Walls s1, s2 reject
(a = 0); all other nodes accept; p = 1. Exact converted counts:

| S_P | {t} | {t, r1} | {t, r2} | {t, r1, r2} |
|---|---|---|---|---|
| converted | 4 | 5 | 5 | 7 |
| converted, walls accept | 4 | 7 | 7 | 9 |

Adding r2 gains 2 given {t, r1} but 1 given {t}: diminishing returns fails.
Neither r1 nor r2 can convert v itself (the truth stops at the rejecting
wall); together they cut every rumor path, so t's slower truth arrives first.
With accepting walls the same sets satisfy diminishing returns (gains 2 ≤ 3).
Expected counts are polynomials in p and the wall acceptance, so the strict
violation persists for p near 1 and wall acceptance near 0. **Not shown:** a
converted gadget that works at every p (the saved gadget's K-rumor-seed trick
should carry over, but I have not derived or checked it).

## Proposition R (monotonicity with rejection)

*In every world, for truth seed sets S ⊆ S′ (disjoint from S_N), every node
that ends rumor under S′ also ends rumor under S, and every node that ends
truth under S also ends truth under S′. Hence saved and converted counts
are monotone in S_P, with any acceptances.*

Write ρ_S(v) and τ_S(v) for the step at which v becomes rumor or truth under
truth seeds S (∞ if never). We show by induction on t:

  (b_t) if τ_S(v) ≤ t then τ_{S′}(v) ≤ τ_S(v);
  (a_t) if ρ_{S′}(v) ≤ t then ρ_S(v) ≤ ρ_{S′}(v).

*Base.* At t = 0 the active nodes are the seeds: τ_S(v) = 0 means v ∈ S ⊆ S′,
and ρ = 0 means v ∈ S_N under both.

*Step (b_t), proved first.* Let τ_S(v) = t > 0: v accepts, has a live edge from
some u with τ_S(u) = t − 1, and is inactive under S before step t. By
(b_{t−1}), τ_{S′}(u) ≤ t − 1, so under S′ the truth reaches v at step
s0 = τ_{S′}(u) + 1 ≤ t. If v is inactive then, it accepts and takes the truth
(the truth wins ties), so τ_{S′}(v) = s0 ≤ t. If v is already truth, also
fine. If v were already rumor under S′ at some s < s0 ≤ t, then by
(a_{t−1}) ρ_S(v) ≤ s < t, contradicting that v is inactive under S before t.

*Step (a_t).* Let ρ_{S′}(v) = t: some u with ρ_{S′}(u) = t − 1 has a live edge
to v, and v does not take the truth at step t under S′. By (a_{t−1}),
ρ_S(u) ≤ t − 1, so under S the rumor reaches v at s1 = ρ_S(u) + 1 ≤ t, unless v
is already active. If v is already rumor under S, then ρ_S(v) < s1 ≤ t. If v is
truth under S by step s1 ≤ t (earlier, or at s1 because the truth arrives
then too and v accepts), then by (b_t) τ_{S′}(v) ≤ t < ∞, so v ends truth under
S′, contradicting ρ_{S′}(v) = t. Otherwise v becomes rumor at s1 ≤ t. ∎

The conclusion follows: ρ_{S′}(v) < ∞ ⇒ ρ_S(v) < ∞, and τ_S(v) < ∞ ⇒
τ_{S′}(v) < ∞. Exposure does not depend on S_P, so saved (exposed and not
rumor) and converted (exposed and truth) can only grow. Taking expectations
over worlds keeps monotonicity.

**Checked:** exhaustively on 300 random 7-node worlds, every seed set
(`test_monotone_with_rejection_per_world`).

## Proposition 3 (Pareto optimality)

Groups c with exposure shares w_c = E_c / E > 0, rates r ∈ [0, 1]^C,
F_λ(r) = Σ_c w_c r_c − λ (max_c r_c − min_c r_c). Call a feasible rate vector r
*Pareto-dominated* if some feasible r′ ≥ r componentwise with r′ ≠ r.

*Claim.* (i) If λ < min_c w_c, F_λ is strictly increasing in every
coordinate, so every maximizer of F_λ over any feasible set is Pareto-optimal.
(ii) If λ > w_g for some group g, there are feasible sets whose unique F_λ
maximizer is Pareto-dominated. (iii) Every maximizer of W_α (any α ≤ 1) is
Pareto-optimal; for α ≤ 0 this needs all rates positive, otherwise W_α = −∞
everywhere and the statement is vacuous.

*Proof.* (i) Let d ≥ 0, d ≠ 0. The one-sided directional derivative of F_λ at r
along d is D = Σ_c w_c d_c − λ (max_{c ∈ M} d_c − min_{c ∈ m} d_c), where M and
m are the sets of groups attaining the max and min of r. Let c* ∈ M attain
max_{c ∈ M} d_c. Since min_{c ∈ m} d_c ≥ 0 and every term of the sum is ≥ 0,
D ≥ Σ_{c ≠ c*} w_c d_c + (w_{c*} − λ) d_{c*}. If d_{c*} > 0 this is > 0 because
λ < w_{c*}; if d_{c*} = 0 then the max term is 0 and D ≥ Σ_c w_c d_c > 0.
F_λ is piecewise linear, so a positive one-sided derivative along the whole
segment from r to r + d gives F_λ(r + d) > F_λ(r). A dominated maximizer would
therefore not be a maximizer.
(ii) Take r with all rates equal to ρ < 1 and r′ = r + δ e_g with 0 < δ ≤ 1 − ρ.
Then r′ dominates r and F_λ(r′) − F_λ(r) = (w_g − λ) δ < 0. On the feasible set
{r, r′}, the unique maximizer is the dominated r.
(iii) W_α is strictly increasing in each positive rate (∂W/∂r_c = E_c r_c^{α−1} > 0).
Leximin maximizers are also Pareto-optimal; plain maximin maximizers are only
weakly Pareto-optimal (raising a non-worst group does not change the min). ∎

**Two groups, H leading.** *Corrected after review (Dec 9):* the threshold w_H holds only
when **both** the chosen and the dominating outcome have r_H ≥ r_L (then F_λ is linear,
(w_H − λ) r_H + (w_L + λ) r_L, on both). If the dominating outcome puts L ahead, the general
threshold min_c w_c = w_L ≈ 0.17 applies: at w_H = 0.83, λ = 0.5, F_λ prefers (0.5, 0.5)
(F = 0.500) to (0.51, 0.70) (F = 0.447), though the second is better for both groups. Strict
parity's overshoot shows such outcomes are feasible in our settings, so the earlier claim
"parity can prefer a dominated outcome only when λ > w_H" was wrong as stated.

**Prediction to check in the λ grid (see overnight log):** DP greedy's (r_H,
r_L) should be Pareto-dominated by another method on the same draw mainly for
λ > w_H. Greedy is not an exact maximizer, so this is a prediction, not a
consequence.

## Proposition 4 (ceiling model: parity is all-or-nothing)

Ceiling model of the paper, below saturation: r_g = β_g k_g / E_g with
k_H + k_L = k, k_g ≥ 0, and β_H > β_L (yield per seed, e.g. β_g = b a_g). Let
w_g = E_g / E and assume k is small enough that no cap binds.

*Claim.* The maximizer of F_λ is
- all seeds in H (total-optimal) if λ < λ*,
- the equal-rate split (the maximin split of Claim 1) if λ > λ*,

with λ* = w_H w_L (β_H − β_L) / (β_H w_L + β_L w_H). Every intermediate split
is optimal only at λ = λ* exactly. In contrast, W_α's maximizer moves
continuously with α (the exploratory paper's k_g ∝ E_g β_g^{α/(1−α)} form).

*Proof.* Parametrize by s = k_L ∈ [0, k]. r_H = β_H (k − s)/E_H decreases and
r_L = β_L s/E_L increases, and they are equal at a unique s_eq. On [0, s_eq]
(H leads) F = (w_H − λ) r_H + (w_L + λ) r_L, linear in s with slope
[−(w_H − λ) β_H / w_H + (w_L + λ) β_L / w_L] / E, which is positive iff
λ (β_H / w_H + β_L / w_L) > β_H − β_L, i.e. iff λ > λ*. On [s_eq, k] (L leads)
F = (w_H + λ) r_H + (w_L − λ) r_L with slope
[−(w_H + λ) β_H / w_H + (w_L − λ) β_L / w_L] / E < 0, since
(w_H + λ)/w_H ≥ 1 ≥ (w_L − λ)/w_L and β_H > β_L. A function linear on each of the
two pieces, decreasing on the second, is maximized at s = 0 if the first slope
is negative and at s = s_eq if positive. ∎

**Numbers.** As β_H/β_L → ∞, λ* → w_H. With β_g = b a_g and the paper's values
(w_H ≈ 0.82, a_H/a_L ≈ 2.9 at μ_L = 0.3) λ* ≈ 0.21. With the first-seed
within-group yields of the exploratory paper (β_H/β_L ≈ 15) λ* ≈ 0.59.
**Check against data:** in the simulated λ grid, DP greedy's seeds in L should
rise sharply somewhere around λ ≈ 0.2–0.6 if the ceiling model's logic holds;
a gradual rise means within-group seed differences (which the ceiling model
leaves out) let parity take intermediate positions.

**Meaning.** In the ceiling model there is no "loose parity": λ either does
nothing or forces exact parity. Welfare is the objective that offers a
continuous trade-off. Any intermediate behaviour of DP greedy in simulation
comes from what the ceiling model leaves out.

## Proposition 5 (diversity constraints in the ceiling model)

Same ceiling model as Proposition 4, yield ratio ρ = β_H / β_L ≥ 1. The
diversity constraint (DC) of Tsang et al. asks that each group do at least as
well as it could on its own with its share of the budget, where the share is
proportional to the group's **number of nodes**: k ν_g with ν_g = n_g / n. With
no spillover, group g's own-share rate is β_g k ν_g / E_g, so the constraint
r_g ≥ β_g k ν_g / E_g is just k_g ≥ k ν_g. Note that ν_g (size) and
w_g = E_g / E (exposure) differ in general: in our SBM, L holds ν_L = 0.3 of the
nodes but only w_L ≈ 0.18 of the exposure.

Let s* = ρ w_L / (w_H + ρ w_L) be maximin's share of seeds in L (the equal-rate
split of Claim 1, k_g ∝ E_g / β_g).

*Claim.* Below saturation, the DC optimum puts exactly k ν_L seeds in L, and

- r_H / r_L = ρ · (ν_H w_L) / (ν_L w_H): DC narrows the yield gap by the
  factor by which L's size share exceeds its exposure share (and widens it if
  L's size share is the smaller one);
- PoF_DC = 1 / (ν_H + ν_L / ρ), which is at most 1 / ν_H however large ρ gets;
- PoF_DC ≤ PoF_maximin = w_H + ρ w_L iff ν_L ≤ s*, with equality iff ν_L = s*
  or ρ = 1. So DC can cost more than maximin: when L is large but rarely
  reached, DC gives it more seeds than equal rates would need.

*Proof.* The two constraints k_L ≥ k ν_L and k_H ≥ k ν_H add up to k, so
together they force k_L = k ν_L. (The L constraint alone already gives this:
total = β_H k_H + β_L k_L decreases in k_L, so the optimum is the smallest
feasible k_L.) Then r_H = β_H k ν_H / E_H and r_L = β_L k ν_L / E_L, whose ratio
is ρ ν_H w_L / (ν_L w_H), and the total is k (β_H ν_H + β_L ν_L), giving
PoF_DC = β_H / (β_H ν_H + β_L ν_L) = 1 / (ν_H + ν_L / ρ).
For the comparison, a split with share x of the seeds in L has
PoF(x) = 1 / (1 − x (1 − 1/ρ)), which increases in x when ρ > 1. Maximin's
split x = s* gives 1 − s* (1 − 1/ρ) = 1 / (w_H + ρ w_L), its known price. DC is
x = ν_L, so PoF_DC ≤ PoF_maximin iff ν_L ≤ s*. ∎

*Special case: exposure shares (ν = w).* If the budget is split by exposure
instead (k_L ≥ k w_L), the same proof gives r_H / r_L = ρ, so DC leaves the
yield gap exactly as it is, and PoF_DC = 1 / (w_H + w_L / ρ) ≤ 1 / w_H.
Here DC never costs more than maximin, because s* ≥ w_L whenever ρ ≥ 1. A
direct proof: (w_H + w_L/ρ)(w_H + ρ w_L) = w_H² + w_L² + w_H w_L (ρ + 1/ρ) ≥
(w_H + w_L)² = 1, since ρ + 1/ρ ≥ 2.

**Checked:** brute force over splits on 2000 random instances with random ν_L,
including instances where DC costs more than maximin
(`test_prop5_diversity_constraints`), and on 2000 with ν = w
(`test_prop5_exposure_shares`).

**Numbers.** With the paper's values (w_H ≈ 0.82, ρ = a_H/a_L ≈ 2.9 at
μ_L = 0.3) and ν_L = 0.3: DC puts 3 of 10 seeds in L, PoF_DC ≈ 1.24 against
maximin's ≈ 1.34 (s* ≈ 0.39, so 3.9 of 10 seeds), and r_H / r_L ≈ 1.5 instead
of 2.9. With exposure shares it would be 1.8 seeds in L and PoF ≈ 1.13.

**Meaning.** DC does not compensate for low receptiveness as such: it gives L
seeds for its size, whatever its acceptance. In our SBM that happens to close
much of the rate gap at a price near maximin's, because L is 30% of the nodes
but only 18% of the exposure. Whether DC is cheaper than maximin depends on
how a group's size compares with how often it is reached, not on ρ alone.

**Check against simulation** (`experiments/dc_sweep.py`, `figures/dc_sweep.md`;
20 draws, k = 10): the prediction fails, because the model has no spillover.
On the SBM, seeds in H already give L more than its own-share target, so total
greedy meets DC in 19–20 of 20 draws for μ_L ≥ 0.3, and DC greedy puts 0 seeds
in L at PoF 1.00 (the model: 3 seeds, PoF ≈ 1.23). DC binds only at
μ_L = 0.15 (1.2 seeds in L, PoF 1.04). The exhaustive check on 34-node graphs
agrees (true PoF of DC 1.00–1.10). The model's ranking, DC cheaper than
maximin, does hold. Prop. 5 is a statement about the no-spillover model, not a
prediction for networks with cross-group spread.

## What the simulations showed (filled in after the overnight runs)

- **Prop. 3:** on converted nodes DP greedy is rarely Pareto-dominated for
  λ ≤ 1 (≤ 35% of draws at k = 10) and often at λ = 8 (45–95%); the rise
  comes between λ = 1 and 2, not exactly at w_H ≈ 0.83. On saved nodes the
  test is uninformative (methods are within noise of each other).
  Welfare greedy never enters the region where parity levels down, and some
  α dominates DP greedy (in means) at λ = 2 and 8 in every converted
  setting at k = 10. See `figures/parity_theory_checks.md`,
  `figures/welfare_sweep.md`.
- **Prop. 4:** no jump; DP greedy's seeds in L rise gradually over
  λ = 0–0.9. λ* from first-seed yields is 0.49–0.63 (converted), inside
  that range; acceptance-only yields give 0.02–0.19, far too low. The
  equal-rate split predicts worst-first's seeds in L within about 2 of 10
  on converted (8.1 vs 8.1 at μ_L = 0.3, k = 10), but not on saved.
