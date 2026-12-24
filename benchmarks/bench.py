"""Exact benchmark tables for pucsminhash-lab.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from pucsminhash.core import (
    append_coords,
    banding_prob,
    collision_prob,
    estimator_mse,
    grid_vectors,
    j_cos_sq,
    j_prod,
    j_wt,
    needed_k,
    pair_census,
    realization_moments,
    scale_vec,
    triangle_census,
)

VALS = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]


def dec(x):
    return f"{float(x):.4f}"


def table1_census_bias():
    print("== 1. Census J_prod vs J_wt (weighted MinHash bias for J_prod) ==")
    for d in (2, 3):
        rows = pair_census(d, VALS)
        distinct = [r for r in rows if r[0] != r[1]]
        bias = [r[3] - r[2] for r in distinct]
        eq = sum(1 for x in bias if x == 0)
        worst = max(distinct, key=lambda r: r[3] - r[2])
        print(
            f"d={d} distinct pairs={len(distinct)} J_prod<=J_wt always="
            f"{all(x >= 0 for x in bias)} equal={eq} "
            f"mean bias={dec(sum(bias) / len(bias))} max bias={max(bias)} "
            f"at A={worst[0]} B={worst[1]} (J_prod={worst[2]}, J_wt={worst[3]})"
        )


def table2_collision_identity():
    print("== 2. Poisson-race collision identity, census d=3 ==")
    rows = pair_census(3, VALS)
    ok_ind = all(collision_prob(a, b, "independent") == jp for a, b, jp, _ in rows)
    ok_sh = all(collision_prob(a, b, "shared") == jw for a, b, _, jw in rows)
    print(f"pairs={len(rows)} independent coupling == J_prod: {ok_ind}; "
          f"shared-uniform coupling == J_wt: {ok_sh}")


def table3_identical_discontinuity():
    print("== 3. Identical inputs vs arbitrarily close distinct inputs ==")
    for v in VALS[1:]:
        a = (v,) * 4
        print(f"constant vector {v}: J_prod(A,A)={j_prod(a, a)} "
              f"(identical inputs collide with prob 1 by construction)")
    a = (F(1, 2), F(1, 2))
    for eps in (F(1, 4), F(1, 16), F(1, 256)):
        b = (F(1, 2) + eps, F(1, 2))
        print(f"A=(1/2,1/2) B=A+({eps},0): collision={j_prod(a, b)}={dec(j_prod(a, b))} "
              f"-> limit 1/3, not 1")
    rows = pair_census(3, VALS)
    selfp = [r[2] for r in rows if r[0] == r[1] and any(r[0])]
    print(f"census d=3 self-similarity J_prod(A,A): min={min(selfp)} "
          f"mean={dec(sum(selfp) / len(selfp))} over {len(selfp)} nonzero vectors")


def table4_triangle():
    print("== 4. Triangle inequality census, d=2, all ordered triples ==")
    for name, sim in (("1-J_prod", j_prod), ("1-J_wt", j_wt), ("1-cos^2", j_cos_sq)):
        viol, total, worst = triangle_census(2, VALS, sim)
        print(f"{name}: violations={viol}/{total} worst slack={worst}")


def table5_estimator():
    print("== 5. Signature estimator MSE: PUCS-style vs weighted for J_prod ==")
    a, b = (F(1, 2), F(1, 2)), (F(1, 2), F(1, 4))
    jp, jw = j_prod(a, b), j_wt(a, b)
    print(f"A={a} B={b} J_prod={jp} J_wt={jw} bias={jw - jp}")
    for k in (1, 4, 16, 64, 256, 1024):
        print(f"k={k:5d} MSE independent={dec(estimator_mse(jp, jp, k))} "
              f"MSE weighted={dec(estimator_mse(jw, jp, k))}")
    print(f"needed k for MSE<=1/1000: independent={needed_k(jp, jp, F(1, 1000))} "
          f"weighted={needed_k(jw, jp, F(1, 1000))} (bias floor {(jw - jp) ** 2})")


def table6_realizations():
    print("== 6. Independent realizations: ratio of expectations vs E[ratio] ==")
    for d in (1, 2, 3, 4, 6, 8):
        a = (F(1, 2),) * d
        ei, eu, er, pe, ph = realization_moments(a, a)
        print(f"d={d} A=B=(1/2)^d J_prod={j_prod(a, a)} E|inter|/E|union|={ei / eu} "
              f"E[|inter|/|union|]={er}={dec(er)} P(A'=B')={pe} P(inter nonempty)={dec(ph)}")


def table7_transforms():
    print("== 7. Scaling / appending / duplicating coordinates ==")
    a, b = (F(1, 2), F(1, 4)), (F(1, 4), F(1, 2))
    for c in (F(1, 16), F(1, 4), F(1, 2), F(1)):
        print(f"scale c={c}: J_prod={j_prod(scale_vec(a, c), scale_vec(b, c))} "
              f"J_wt={j_wt(scale_vec(a, c), scale_vec(b, c))} (J_wt scale-invariant)")
    x, y = (F(1, 2), F(0)), (F(0), F(1, 2))
    print(f"disjoint halves J_prod={j_prod(x, y)}; append 3 zeros: "
          f"{j_prod(append_coords(x, [F(0)] * 3), append_coords(y, [F(0)] * 3))}; "
          f"append 1 one: {j_prod(append_coords(x, [F(1)]), append_coords(y, [F(1)]))}; "
          f"append 4 ones: {j_prod(append_coords(x, [F(1)] * 4), append_coords(y, [F(1)] * 4))}; "
          f"duplicate x3: {j_prod(x * 3, y * 3)}")


def table8_banding():
    print("== 8. LSH banding candidate probability 1-(1-J^r)^b ==")
    for j in (F(1, 3), F(1, 2), F(4, 5), F(1)):
        print(f"J={j}: r=2,b=8 -> {dec(banding_prob(j, 2, 8))}; "
              f"r=4,b=16 -> {dec(banding_prob(j, 4, 16))}")


def table9_ranking():
    print("== 9. Ranking distortion J_wt vs J_prod, census d=3 ==")
    vecs = grid_vectors(3, VALS)
    n = len(vecs)
    jp = [[j_prod(vecs[i], vecs[j]) for j in range(n)] for i in range(n)]
    jw = [[j_wt(vecs[i], vecs[j]) for j in range(n)] for i in range(n)]
    inv = tot = 0
    nn_miss = 0
    for q in range(n):
        cand = [i for i in range(n) if i != q]
        for ii, x in enumerate(cand):
            for y in cand[ii + 1:]:
                tot += 1
                if (jp[q][x] - jp[q][y]) * (jw[q][x] - jw[q][y]) < 0:
                    inv += 1
        best_p = max(jp[q][i] for i in cand)
        best_w = max(jw[q][i] for i in cand)
        if all(jp[q][i] < best_p for i in cand if jw[q][i] == best_w):
            nn_miss += 1
    print(f"strict order inversions={inv}/{tot}={dec(F(inv, tot))}; "
          f"queries whose J_wt-nearest set contains no J_prod-nearest: {nn_miss}/{n}")


if __name__ == "__main__":
    table1_census_bias()
    table2_collision_identity()
    table3_identical_discontinuity()
    table4_triangle()
    table5_estimator()
    table6_realizations()
    table7_transforms()
    table8_banding()
    table9_ranking()
