"""Regression checks for the endpoint implementation and timing discussion."""

from fractions import Fraction as F
import math
from pathlib import Path
import unittest


class RadiusTimingTests(unittest.TestCase):
    def test_cached_endpoint_identity_exactly(self):
        for q in (F(1,10),F(1,2),F(9,10)):
            for old,current,Ld in ((F(-1),F(1,10),F(11,10)),
                                   (F(2,3),F(5,7),F(8,9)),
                                   (F(3),F(3),F(0))):
                # Ld*c = current-old; use the product, including Ld=0.
                old_slack=current-(q*Ld-q*q*(current-old))/(1-q*q)
                cached=current-q*q*old-q*Ld
                self.assertEqual((1-q*q)*old_slack,cached)
                self.assertEqual(old_slack>0,cached>0)

    def test_fixed_ratio_does_not_bound_acceptance_gain(self):
        q, cosine = F(9, 10), F(-3, 5)
        rho = (1 - cosine*q)/(1 + q)
        self.assertEqual(rho, F(77, 95))
        def first(factor):
            return next(k for k in range(1, 101)
                        if F(3, 5)*q**k + F(1, 100) > factor*q**k)
        ball, pair = first(F(1)), first(rho)
        self.assertEqual((ball, pair), (36, 29))
        estimate = math.log(1/float(rho))/math.log(1/float(q))
        self.assertGreater(ball-pair, estimate)

    def test_manuscript_does_not_claim_a_universal_step_ceiling(self):
        source = (Path(__file__).parent/'body_instances.tex').read_text()
        self.assertNotIn('There is a general ceiling here', source)
        self.assertNotIn('so the enclosure is not where their effort belongs', source)


if __name__ == '__main__':
    unittest.main()
