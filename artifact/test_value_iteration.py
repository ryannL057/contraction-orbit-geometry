"""Unit tests for the exact-rational value-iteration certificate."""

from __future__ import annotations

import copy
import unittest
from fractions import Fraction

from reproduce_value_iteration import (
    ExactMDP,
    build_gridworld,
    check_policy,
    reproduce,
    verify_artifact,
)


class ExactValueIterationTests(unittest.TestCase):
    def test_gridworld_reproduces_and_verifies(self) -> None:
        record = reproduce(build_gridworld(4, 4), audit_horizon=120)
        verify_artifact(record)
        self.assertEqual(record["post_certificate_policy_changes"], 0)

    def test_bad_discount_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_gridworld(4, 4, Fraction(1))

    def test_tie_returns_not_certified(self) -> None:
        mdp = ExactMDP(
            width=1,
            height=1,
            gamma=Fraction(1, 2),
            goal=0,
            trap=0,
            actions=(("a", "b"),),
            transitions=((((0, Fraction(1), Fraction(0)),), ((0, Fraction(1), Fraction(0)),)),),
        )
        result = check_policy(mdp, (Fraction(0),), Fraction(0))
        self.assertFalse(result.unique)
        self.assertFalse(result.certified)

    def test_strict_threshold_cases(self) -> None:
        mdp = ExactMDP(
            width=1,
            height=2,
            gamma=Fraction(1, 2),
            goal=1,
            trap=1,
            actions=(("stay", "move"), ("stay",)),
            transitions=(
                (
                    ((0, Fraction(1), Fraction(1)),),
                    ((1, Fraction(1), Fraction(0)),),
                ),
                (((1, Fraction(1), Fraction(0)),),),
            ),
        )
        values = (Fraction(0), Fraction(0))
        # Margin is one and L=1, so strict acceptance holds below radius one,
        # fails at equality, and fails above it.
        self.assertTrue(check_policy(mdp, values, Fraction(4, 5)).certified)
        self.assertFalse(check_policy(mdp, values, Fraction(1)).certified)
        self.assertFalse(check_policy(mdp, values, Fraction(6, 5)).certified)

    def test_digest_tampering_is_detected(self) -> None:
        record = reproduce(build_gridworld(4, 4), audit_horizon=120)
        tampered = copy.deepcopy(record)
        tampered["mdp"]["gamma"] = "8/10"
        with self.assertRaises(AssertionError):
            verify_artifact(tampered)

    def test_initial_value_is_explicit_and_tamper_checked(self) -> None:
        record = reproduce(build_gridworld(4, 4), audit_horizon=120)
        self.assertEqual(record["initial_value"], {"kind": "constant", "value": "0/1"})
        tampered = copy.deepcopy(record)
        tampered["initial_value"]["value"] = "1/1"
        with self.assertRaises(AssertionError):
            verify_artifact(tampered)


if __name__ == "__main__":
    unittest.main()
