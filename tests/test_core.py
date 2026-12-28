import unittest
from fractions import Fraction as F

from c3splat_lab import (
    dyadic_entropy,
    independent_bits,
    causal_bits,
    saving_fraction,
    breakeven_overlap,
    effective_overlap,
    net_token_gain,
    gate_threshold,
    cumulative_coverage,
    coverage_saving,
    order_saving,
    best_order,
    serial_depth,
    census_saving_sign,
)

H0 = F(7, 4)  # dyadic (1/2, 1/4, 1/8, 1/8)
N = 1024


class TestEntropy(unittest.TestCase):
    def test_dyadic_entropy_exact(self):
        self.assertEqual(dyadic_entropy([F(1, 2), F(1, 4), F(1, 8), F(1, 8)]), H0)
        self.assertEqual(dyadic_entropy([F(1, 2), F(1, 2)]), 1)
        self.assertEqual(dyadic_entropy([F(1)]), 0)

    def test_dyadic_rejects(self):
        with self.assertRaises(ValueError):
            dyadic_entropy([F(1, 3), F(2, 3)])
        with self.assertRaises(ValueError):
            dyadic_entropy([F(1, 2), F(1, 4)])


class TestSaving(unittest.TestCase):
    def test_independent(self):
        self.assertEqual(independent_bits(8, N, H0), 14336)

    def test_saving_linear_in_q(self):
        # V=8: saving = (7/8) q exactly when geometry/error are free.
        for q in [F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4), F(1)]:
            self.assertEqual(saving_fraction(8, N, H0, q), F(7, 8) * q)

    def test_saving_grows_with_views_saturates(self):
        vals = [saving_fraction(v, N, H0, F(1, 4)) for v in (2, 4, 8, 16, 32)]
        self.assertEqual(vals, [F(1, 8), F(3, 16), F(7, 32), F(15, 64), F(31, 128)])
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        self.assertTrue(all(v < F(1, 4) for v in vals))  # bounded by q

    def test_first_view_never_saves(self):
        self.assertEqual(saving_fraction(1, N, H0, F(1)), 0)
        self.assertEqual(causal_bits(1, N, H0, F(1)), N * H0)

    def test_geometry_can_flip_sign(self):
        self.assertEqual(saving_fraction(8, N, H0, F(1, 4), 448), 0)
        self.assertEqual(saving_fraction(8, N, H0, F(1, 4), 896), F(-7, 32))


class TestBreakeven(unittest.TestCase):
    def test_breakeven_values(self):
        self.assertEqual(breakeven_overlap(N, H0, 224), F(1, 8))
        self.assertEqual(breakeven_overlap(N, H0, 448), F(1, 4))
        self.assertEqual(breakeven_overlap(N, H0, 0), 0)

    def test_error_raises_breakeven(self):
        self.assertEqual(breakeven_overlap(N, H0, 224, F(1, 8), 4), F(7, 40))
        self.assertEqual(breakeven_overlap(N, H0, 224, F(1, 4), 4), F(7, 24))

    def test_conditioning_never_pays_past_error_cliff(self):
        # e*c >= H0: no overlap rescues conditioning.
        self.assertIsNone(breakeven_overlap(N, H0, 224, F(7, 16), 4))
        self.assertIsNone(breakeven_overlap(N, H0, 0, F(1, 2), 4))
        self.assertEqual(net_token_gain(H0, F(7, 16), 4), 0)
        self.assertEqual(net_token_gain(H0, F(1, 2), 4), F(-1, 4))

    def test_gate_threshold(self):
        self.assertEqual(gate_threshold(H0, 4), F(9, 16))

    def test_gating_beats_ungated(self):
        # Half the overlapped tokens reliable (r=1), half r=1/4, q=1/2.
        ungated = F(1, 2) * (F(1, 2) * net_token_gain(H0, 0, 4)
                              + F(1, 2) * net_token_gain(H0, F(3, 4), 4))
        gated = F(1, 2) * F(1, 2) * net_token_gain(H0, 0, 4)
        self.assertEqual(ungated, F(1, 8))
        self.assertEqual(gated, F(7, 16))
        self.assertGreater(gated, ungated)


class TestReferences(unittest.TestCase):
    def test_effective_overlap_diminishing(self):
        vals = [effective_overlap([(F(1, 4), F(1))] * k) for k in range(1, 7)]
        self.assertEqual(vals, [F(1, 4), F(7, 16), F(37, 64), F(175, 256),
                                F(781, 1024), F(3367, 4096)])
        gains = [b - a for a, b in zip(vals, vals[1:])]
        self.assertTrue(all(g2 < g1 for g1, g2 in zip(gains, gains[1:])))

    def test_reliability_discounts_overlap(self):
        self.assertEqual(effective_overlap([(F(1, 2), F(1, 2))]), F(1, 4))
        self.assertEqual(
            effective_overlap([(F(1, 2), F(1, 2)), (F(1, 2), F(1, 2))]), F(7, 16))
        self.assertEqual(effective_overlap([(F(1), F(0))]), 0)

    def test_cumulative_coverage(self):
        self.assertEqual(cumulative_coverage(F(1, 4), 4), F(175, 256))
        self.assertEqual(cumulative_coverage(F(1, 4), 8), F(58975, 65536))

    def test_coverage_saving_beats_fixed_q(self):
        self.assertEqual(coverage_saving(8, N, H0, F(1, 4)), F(72097, 131072))
        self.assertGreater(coverage_saving(8, N, H0, F(1, 4)),
                           saving_fraction(8, N, H0, F(1, 4)))


class TestOrder(unittest.TestCase):
    def setUp(self):
        self.ov = [[F(0) if i == j else F(1, 2) ** abs(i - j)
                    for j in range(4)] for i in range(4)]

    def test_sequential_is_best_on_a_line(self):
        best, val = best_order(self.ov, N, H0)
        self.assertEqual(val, 3220)
        self.assertEqual(order_saving((0, 1, 2, 3), self.ov, N, H0), 3220)

    def test_ends_in_order_is_worst(self):
        self.assertEqual(order_saving((0, 3, 1, 2), self.ov, N, H0), 2800)
        self.assertLess(F(2800), F(3220))

    def test_serial_depth(self):
        self.assertEqual(serial_depth(8, conditioned=True), 8)
        self.assertEqual(serial_depth(8, conditioned=False), 1)


class TestCensus(unittest.TestCase):
    def test_census_sign(self):
        qs = [F(i, 8) for i in range(9)]
        gs = [0, 112, 224, 448, 896, 1792]
        self.assertEqual(census_saving_sign(qs, gs, N, H0),
                         {"saves": 33, "breaks_even": 5, "costs": 16, "total": 54})

    def test_census_with_error(self):
        qs = [F(i, 8) for i in range(9)]
        gs = [0, 112, 224, 448, 896, 1792]
        self.assertEqual(
            census_saving_sign(qs, gs, N, H0, error=F(1, 4), correction_bits=4),
            {"saves": 25, "breaks_even": 1, "costs": 28, "total": 54})


if __name__ == "__main__":
    unittest.main()
