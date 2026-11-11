"""The stopping demonstration must fail if any of its guarantees is broken.

A demonstration that only reports "the smaller radius fired sooner" proves
nothing. These tests check the three things that give it content: the instances
really are q-contractions inside the proved region, the certified decision really
never flips afterwards, and a radius below Sigma really is unsound.
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np

import demonstrate_directional_stopping as demo

HERE = Path(__file__).resolve().parent
RECORD = HERE / "artifacts/directional_stopping_demo.json"


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.record = json.loads(RECORD.read_text())

    def test_every_run_sits_inside_the_proved_region(self) -> None:
        # G-D2. A run outside eq:angular-region would make the comparison cite a
        # theorem that does not apply to it.
        for row in self.record["runs"]:
            self.assertGreaterEqual(row["cosine_at_fire"], 199 / 200)
            self.assertGreaterEqual(row["dimension"], 2)
        self.assertTrue(4 / 5 <= self.record["q"] <= 83 / 100)

    def test_contraction_bound_is_measured_not_assumed(self) -> None:
        # G-D1.
        for row in self.record["runs"]:
            self.assertLessEqual(row["lipschitz"], self.record["q"] + 1e-9)

    def test_the_directional_test_never_fires_later(self) -> None:
        # G-D3.
        for row in self.record["runs"]:
            self.assertLessEqual(row["directional_step"], row["classical_step"])

    def test_the_decision_never_flips_after_acceptance(self) -> None:
        # G-D4. This is the soundness probe; a non-positive tail margin would
        # mean the certified decision changed, which the theorem forbids.
        for row in self.record["runs"]:
            self.assertEqual(row["tail_steps_checked"], 200)
            self.assertGreater(row["min_tail_margin"], 0.0)

    def test_all_three_branches_of_the_support_are_exercised(self) -> None:
        # Without this the demonstration would only cover the aligned corner,
        # where Sigma = q and the second- and third-step supports never bind.
        worst = {row["worst_step_in_sigma"] for row in self.record["runs"]}
        self.assertEqual(worst, {1, 2, 3})

    def test_nonlinear_and_high_dimensional_instances_are_present(self) -> None:
        kinds = {row["kind"] for row in self.record["runs"]}
        self.assertIn("nonlinear", kinds)
        self.assertIn("nonnormal", kinds)
        self.assertTrue(any(row["dimension"] > 2 for row in self.record["runs"]))

    def test_a_radius_below_sigma_is_unsound(self) -> None:
        # G-D7, the criterion that keeps the comparison from being a tautology.
        bad = self.record["falsification"]
        self.assertGreater(bad["attained_by_compatible_rotation"],
                           bad["shrunk_radius"])
        self.assertGreater(bad["violation"], 0.0)

    def test_sigma_agrees_with_the_archived_ceiling(self) -> None:
        # G-D6.
        for row in self.record["consistency"]["checks"]:
            self.assertLess(row["difference"], 1e-9)

    def test_the_step_saving_is_not_the_radius_ratio(self) -> None:
        # The reported correction: the naive figure a reader would take from the
        # ceiling is about three times the true saving. If these ever coincide,
        # the manuscript paragraph explaining the gap has become wrong.
        for row in self.record["runs"]:
            self.assertLess(abs(row["steps_saved"] - row["steps_saved_predicted"]),
                            1.0 + 1e-9)
            self.assertGreater(row["steps_saved_naive_radius_ratio"],
                               2 * row["steps_saved_predicted"])


class SanityTests(unittest.TestCase):
    def test_classical_radius_is_the_picard_constant(self) -> None:
        for q in (0.5, 0.83, 0.95):
            self.assertAlmostEqual(demo.classical_radius(q), q / (1 - q), places=12)

    def test_sigma_is_at_least_the_first_step_support(self) -> None:
        for cosine in (0.995, 0.998, 1.0):
            value, _ = demo.sigma_radius(demo.Q, cosine)
            self.assertGreaterEqual(value, demo.Q - 1e-12)
            self.assertLess(value, demo.classical_radius(demo.Q))

    def test_aligned_edge_closed_form_matches_the_prediction(self) -> None:
        # The manuscript states log(2/(2-q))/log(1/q) on the aligned edge, where
        # Sigma = q. Check it against the general formula the script uses.
        q = demo.Q
        stated = math.log(2 / (2 - q)) / math.log(1 / q)
        general = math.log((2 * q) / (q + (1 - q) * q)) / math.log(1 / q)
        self.assertAlmostEqual(stated, general, places=12)
        self.assertLess(stated, 3.0)

    def test_tanh_instance_is_genuinely_nonlinear(self) -> None:
        step, matrix = demo.make_instance("nonlinear", 2, 0.002, "nonlinear")
        self.assertIsNone(matrix)
        left = np.array([0.9, 0.3])
        right = np.array([-0.4, 0.8])
        combined = step(left + right)
        separate = step(left) + step(right)
        self.assertGreater(float(np.linalg.norm(combined - separate)), 1e-3)


if __name__ == "__main__":
    unittest.main()
