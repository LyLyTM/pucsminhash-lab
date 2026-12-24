"""Exact small-model laboratory for Product Jaccard similarity and
MinHash-style consistent sampling.

Model defined by this lab (only the abstract of arXiv:2612.38366 was read;
the authors' PUCS construction and experiments are not reproduced):

- A vector is a tuple of Fractions in [0, 1]^d.
- Product Jaccard:  J_prod(A, B) = sum(a_i b_i) / sum(a_i + b_i - a_i b_i).
- Weighted Jaccard: J_wt(A, B)   = sum(min(a_i, b_i)) / sum(max(a_i, b_i)).
- Poisson-race collision model: each coordinate i emits arrivals at rate 1;
  an arrival is retained for A with probability a_i and for B with
  probability b_i, independently across the two objects (distinct objects).
  The first arrival retained by at least one object is of type
  both / A-only / B-only with rates sum(a_i b_i), sum(a_i (1-b_i)),
  sum((1-a_i) b_i), so the collision probability (first retained arrival
  is shared) is exactly J_prod.  Identical inputs are the special case the
  abstract states always collide; the lab measures the discontinuity
  between that case and the distinct-but-arbitrarily-close limit.
- Shared-uniform coupling: an arrival carries one uniform u retained by A
  iff u < a_i and by B iff u < b_i; the same race then collides with
  probability exactly J_wt.  This is the coupling weighted MinHash
  effectively implements, so it is biased as an estimator of J_prod.
- Independent realizations: A' includes i with probability a_i, B' with
  probability b_i, all independent.  E|A' cap B'| / E|A' cup B'| = J_prod
  exactly, but E[|A' cap B'| / |A' cup B'|] differs (ratio of expectations
  vs expectation of ratio).

All arithmetic is exact (Fraction).  No randomness anywhere: censuses
enumerate finite grids completely.
"""

from fractions import Fraction
from itertools import product

F = Fraction


def _check(a, b):
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    for x in a + b:
        if not (F(0) <= x <= F(1)):
            raise ValueError("coordinates must lie in [0, 1]")


def j_prod(a, b):
    """Product Jaccard; 0/0 (both zero vectors) is defined as 1."""
    _check(a, b)
    num = sum(x * y for x, y in zip(a, b))
    den = sum(x + y - x * y for x, y in zip(a, b))
    if den == 0:
        return F(1)
    return num / den


def j_wt(a, b):
    """Weighted Jaccard; 0/0 defined as 1."""
    _check(a, b)
    num = sum(min(x, y) for x, y in zip(a, b))
    den = sum(max(x, y) for x, y in zip(a, b))
    if den == 0:
        return F(1)
    return num / den


def j_cos_sq(a, b):
    """Squared cosine similarity (exact); zero vector against anything = 0,
    except both zero = 1.  Squared so everything stays rational."""
    _check(a, b)
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    if na == 0 and nb == 0:
        return F(1)
    if na == 0 or nb == 0:
        return F(0)
    dot = sum(x * y for x, y in zip(a, b))
    return dot * dot / (na * nb)


def race_rates(a, b, coupling="independent"):
    """(both, a_only, b_only) arrival rates of the first-retained race."""
    _check(a, b)
    if coupling == "independent":
        both = sum(x * y for x, y in zip(a, b))
        a_only = sum(x * (1 - y) for x, y in zip(a, b))
        b_only = sum((1 - x) * y for x, y in zip(a, b))
    elif coupling == "shared":
        both = sum(min(x, y) for x, y in zip(a, b))
        a_only = sum(max(x - y, F(0)) for x, y in zip(a, b))
        b_only = sum(max(y - x, F(0)) for x, y in zip(a, b))
    else:
        raise ValueError("unknown coupling")
    return both, a_only, b_only


def collision_prob(a, b, coupling="independent"):
    """P(first retained arrival is shared); no arrivals at all -> 1."""
    both, a_only, b_only = race_rates(a, b, coupling)
    total = both + a_only + b_only
    if total == 0:
        return F(1)
    return both / total


def grid_vectors(d, values):
    return [tuple(v) for v in product(values, repeat=d)]


def pair_census(d, values):
    """All unordered pairs (including self-pairs) on the grid with their
    J_prod / J_wt values."""
    vecs = grid_vectors(d, values)
    rows = []
    for i, a in enumerate(vecs):
        for b in vecs[i:]:
            rows.append((a, b, j_prod(a, b), j_wt(a, b)))
    return rows


def triangle_census(d, values, sim):
    """Check 1 - sim satisfies the triangle inequality on every ordered
    triple of grid vectors.  Returns (violations, total, worst_slack)
    where slack = d(x,z) - d(x,y) - d(y,z) must be <= 0."""
    vecs = grid_vectors(d, values)
    dist = {}
    for x in vecs:
        for y in vecs:
            dist[(x, y)] = 1 - sim(x, y)
    violations = 0
    total = 0
    worst = None
    for x in vecs:
        for y in vecs:
            dxy = dist[(x, y)]
            for z in vecs:
                total += 1
                slack = dist[(x, z)] - dxy - dist[(y, z)]
                if slack > 0:
                    violations += 1
                if worst is None or slack > worst:
                    worst = slack
    return violations, total, worst


def estimator_mse(p_collision, target, k):
    """MSE of the k-signature collision-frequency estimator of `target`
    when each signature collides with probability p_collision."""
    bias = p_collision - target
    var = p_collision * (1 - p_collision) / k
    return bias * bias + var


def needed_k(p_collision, target, mse_budget):
    """Smallest signature length k whose estimator MSE <= mse_budget,
    or None if the bias floor alone exceeds the budget."""
    bias = p_collision - target
    if bias * bias > mse_budget:
        return None
    if p_collision in (F(0), F(1)):
        return 1
    # var = p(1-p)/k <= budget - bias^2
    room = mse_budget - bias * bias
    k = 1
    while p_collision * (1 - p_collision) / k > room:
        k += 1
    return k


def realization_moments(a, b):
    """Enumerate all independent realizations A', B' exactly.

    Returns (E|inter|, E|union|, E[|inter|/|union| with 0/0 := 1],
    P(A' == B'), P(inter nonempty))."""
    _check(a, b)
    d = len(a)
    e_inter = F(0)
    e_union = F(0)
    e_ratio = F(0)
    p_equal = F(0)
    p_hit = F(0)
    for mask_a in range(1 << d):
        pa = F(1)
        for i in range(d):
            pa *= a[i] if (mask_a >> i) & 1 else (1 - a[i])
        if pa == 0:
            continue
        for mask_b in range(1 << d):
            pb = F(1)
            for i in range(d):
                pb *= b[i] if (mask_b >> i) & 1 else (1 - b[i])
            if pb == 0:
                continue
            p = pa * pb
            inter = bin(mask_a & mask_b).count("1")
            union = bin(mask_a | mask_b).count("1")
            e_inter += p * inter
            e_union += p * union
            e_ratio += p * (F(inter, union) if union else F(1))
            if mask_a == mask_b:
                p_equal += p
            if inter:
                p_hit += p
    return e_inter, e_union, e_ratio, p_equal, p_hit


def banding_prob(j, r, b):
    """LSH banding candidate probability 1 - (1 - j^r)^b, exact."""
    return 1 - (1 - j ** r) ** b


def scale_vec(a, c):
    return tuple(c * x for x in a)


def append_coords(a, extra):
    return a + tuple(extra)
