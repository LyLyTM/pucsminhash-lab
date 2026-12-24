import unittest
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
    race_rates,
    realization_moments,
    scale_vec,
    triangle_census,
)

VALS = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)]


class TestSimilarities(unittest.TestCase):
    def test_binary_recovery(self):
        # On {0,1}^d, J_prod = J_wt = classical Jaccard.
        for a, b, jp, jw in pair_census(3, [F(0), F(1)]):
            self.assertEqual(jp, jw)
            inter = sum(1 for x, y in zip(a, b) if x and y)
            union = sum(1 for x, y in zip(a, b) if x or y)
            self.assertEqual(jp, F(inter, union) if union else F(1))

    def test_zero_vectors(self):
        z = (F(0), F(0))
        self.assertEqual(j_prod(z, z), F(1))
        self.assertEqual(j_prod(z, (F(1, 2), F(0))), F(0))
        self.assertEqual(j_wt(z, z), F(1))

    def test_prod_never_exceeds_wt_census(self):
        for d in (2, 3):
            for a, b, jp, jw in pair_census(d, VALS):
                self.assertLessEqual(jp, jw)

    def test_max_bias_census_d3(self):
        rows = [r for r in pair_census(3, VALS) if r[0] != r[1]]
        self.assertEqual(max(r[3] - r[2] for r in rows), F(7, 12))
        self.assertEqual(sum(1 for r in rows if r[3] == r[2]), 2044)

    def test_self_similarity_constant(self):
        for v, expect in ((F(1, 4), F(1, 7)), (F(1, 2), F(1, 3)),
                          (F(3, 4), F(3, 5)), (F(1), F(1))):
            self.assertEqual(j_prod((v,) * 4, (v,) * 4), expect)
            self.assertEqual(j_prod((v,) * 4, (v,) * 4), v / (2 - v))

    def test_near_identical_limit(self):
        a = (F(1, 2), F(1, 2))
        vals = [j_prod(a, (F(1, 2) + eps, F(1, 2)))
                for eps in (F(1, 4), F(1, 16), F(1, 256))]
        self.assertTrue(all(v > F(1, 3) for v in vals))
        self.assertTrue(vals[0] > vals[1] > vals[2])

    def test_validation(self):
        with self.assertRaises(ValueError):
            j_prod((F(2),), (F(1),))
        with self.assertRaises(ValueError):
            j_prod((F(1),), (F(1), F(0)))


class TestCollisionRace(unittest.TestCase):
    def test_independent_coupling_is_j_prod_census(self):
        for a, b, jp, _ in pair_census(3, VALS):
            self.assertEqual(collision_prob(a, b, "independent"), jp)

    def test_shared_coupling_is_j_wt_census(self):
        for a, b, _, jw in pair_census(3, VALS):
            self.assertEqual(collision_prob(a, b, "shared"), jw)

    def test_race_rates_sum(self):
        a, b = (F(1, 2), F(1, 4)), (F(3, 4), F(1, 2))
        both, ao, bo = race_rates(a, b, "independent")
        self.assertEqual(both, sum(x * y for x, y in zip(a, b)))
        self.assertEqual(both + ao + bo,
                         sum(x + y - x * y for x, y in zip(a, b)))


class TestTriangle(unittest.TestCase):
    def test_prod_metric_census(self):
        viol, total, worst = triangle_census(2, VALS, j_prod)
        self.assertEqual((viol, total), (0, 15625))
        self.assertLessEqual(worst, 0)

    def test_wt_metric_census(self):
        viol, _, _ = triangle_census(2, VALS, j_wt)
        self.assertEqual(viol, 0)

    def test_cos_sq_not_metric_census(self):
        viol, total, worst = triangle_census(2, VALS, j_cos_sq)
        self.assertEqual(viol, 2704)
        self.assertEqual(worst, F(72, 289))


class TestEstimator(unittest.TestCase):
    def test_mse_bias_floor(self):
        jp, jw = F(3, 11), F(3, 4)
        self.assertEqual(estimator_mse(jw, jp, 10 ** 9),
                         (jw - jp) ** 2 + jw * (1 - jw) / 10 ** 9)
        self.assertGreater(estimator_mse(jw, jp, 1024), F(1, 5))

    def test_needed_k(self):
        self.assertEqual(needed_k(F(3, 11), F(3, 11), F(1, 1000)), 199)
        self.assertIsNone(needed_k(F(3, 4), F(3, 11), F(1, 1000)))

    def test_banding(self):
        self.assertEqual(banding_prob(F(1), 4, 16), F(1))
        self.assertEqual(banding_prob(F(0), 4, 16), F(0))
        self.assertLess(banding_prob(F(1, 3), 4, 16), F(1, 5))
        self.assertGreater(banding_prob(F(4, 5), 4, 16), F(99, 100))


class TestRealizations(unittest.TestCase):
    def test_ratio_of_expectations_is_j_prod(self):
        for a, b in (((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2))),
                     ((F(1, 4), F(3, 4)), (F(3, 4), F(1, 4))),
                     ((F(1, 2),) * 3, (F(1, 2),) * 3)):
            ei, eu, er, pe, ph = realization_moments(a, b)
            self.assertEqual(ei / eu, j_prod(a, b))

    def test_expectation_of_ratio_differs(self):
        a = (F(1, 2), F(1, 2))
        _, _, er, pe, ph = realization_moments(a, a)
        self.assertEqual(er, F(3, 8))
        self.assertGreater(er, j_prod(a, a))
        self.assertEqual(pe, F(1, 4))
        self.assertEqual(ph, F(7, 16))


class TestTransforms(unittest.TestCase):
    def test_scaling(self):
        a, b = (F(1, 2), F(1, 4)), (F(1, 4), F(1, 2))
        seq = [j_prod(scale_vec(a, c), scale_vec(b, c))
               for c in (F(1, 16), F(1, 4), F(1, 2), F(1))]
        self.assertEqual(seq, [F(1, 95), F(1, 23), F(1, 11), F(1, 5)])
        # J_wt is scale-invariant, J_prod is not.
        self.assertEqual(j_wt(scale_vec(a, F(1, 16)), scale_vec(b, F(1, 16))),
                         j_wt(a, b))

    def test_append_and_duplicate(self):
        x, y = (F(1, 2), F(0)), (F(0), F(1, 2))
        self.assertEqual(j_prod(x, y), F(0))
        self.assertEqual(
            j_prod(append_coords(x, [F(0)] * 3), append_coords(y, [F(0)] * 3)), F(0))
        self.assertEqual(
            j_prod(append_coords(x, [F(1)]), append_coords(y, [F(1)])), F(1, 2))
        self.assertEqual(
            j_prod(append_coords(x, [F(1)] * 4), append_coords(y, [F(1)] * 4)), F(4, 5))
        self.assertEqual(j_prod(x * 3, y * 3), j_prod(x, y))

    def test_ranking_inversions_exist(self):
        vecs = grid_vectors(2, VALS)
        inv = 0
        for q in vecs:
            cand = [v for v in vecs if v != q]
            for i, x in enumerate(cand):
                for y in cand[i + 1:]:
                    if (j_prod(q, x) - j_prod(q, y)) * (j_wt(q, x) - j_wt(q, y)) < 0:
                        inv += 1
        self.assertGreater(inv, 0)


if __name__ == "__main__":
    unittest.main()
