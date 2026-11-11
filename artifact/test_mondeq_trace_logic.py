"""Regression tests for monDEQ trace indexing and empirical audits."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from reproduce_mondeq_mnist import (
    evaluate_pr_candidates,
    evaluate_traces,
    future_change_mask,
    peaceman_rachford_step,
    select_alpha_index,
    stable_prediction_steps,
    summarise_candidate_rule,
    summarise_rule,
    tune_relative_thresholds,
)
from spectral_enclosure import sigma_max_enclosure, sigma_max_upper


class MondeqTraceLogicTests(unittest.TestCase):
    def test_future_change_mask_uses_the_complete_horizon(self) -> None:
        predictions = np.asarray(
            [[0, 0, 1, 1, 1, 0], [2, 2, 2, 2, 2, 2]],
            dtype=np.int64,
        )
        expected = np.asarray(
            [[True, True, True, True, True, False],
             [False, False, False, False, False, False]],
        )
        np.testing.assert_array_equal(future_change_mask(predictions), expected)

    def test_stability_and_stopped_accuracy_share_one_based_steps(self) -> None:
        predictions = np.asarray([[0, 0, 1, 1, 1, 0], [2, 2, 2, 2, 2, 2]])
        steps = stable_prediction_steps(predictions, run_length=3, budget=6)
        np.testing.assert_array_equal(steps, np.asarray([5, 3]))
        summary = summarise_rule(
            steps,
            future_change_mask(predictions),
            predictions,
            labels=np.asarray([1, 2]),
        )
        self.assertEqual(summary["later_changed"], 1)
        self.assertEqual(summary["accuracy_at_stop"], 1.0)

    def test_trace_collector_has_one_prediction_per_iteration(self) -> None:
        inputs = torch.tensor([[1.0], [-1.0], [0.5]], dtype=torch.float64)
        labels = torch.tensor([0, 1, 0])
        damped = 0.5 * torch.eye(2, dtype=torch.float64)
        input_weight = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
        input_bias = torch.zeros(2, dtype=torch.float64)
        output_weight = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64)
        output_bias = torch.zeros(2, dtype=torch.float64)
        pair_lipschitz = (
            output_weight.unsqueeze(0) - output_weight.unsqueeze(1)
        ).norm(dim=-1)
        pair_lipschitz.fill_diagonal_(float("inf"))

        result = evaluate_traces(
            inputs,
            labels,
            alpha=1.0,
            damped_operator=damped,
            input_weight=input_weight,
            input_bias=input_bias,
            output_weight=output_weight,
            output_bias=output_bias,
            pair_lipschitz=pair_lipschitz,
            radius_factor=1.0,
            batch_size=2,
            budget=4,
            horizon=6,
            collect_slack=False,
        )
        self.assertEqual(result["prediction"].shape, (3, 6))
        self.assertEqual(result["changed"].shape, (3, 6))
        self.assertEqual(result["d"].shape, (3, 6))

    def test_bad_prediction_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            future_change_mask(np.asarray([1, 2, 3]))

    def test_alpha_selection_minimises_enclosure_and_breaks_ties_by_alpha(self) -> None:
        alphas = np.asarray([0.3, 0.1, 0.2])
        bounds = np.asarray([0.8, 0.7, 0.7])
        self.assertEqual(select_alpha_index(alphas, bounds), 1)
        self.assertEqual(
            select_alpha_index(np.asarray([0.1, 0.2]), np.asarray([0.9, 0.8])),
            1,
        )

    def test_calibration_threshold_selection_is_deterministic(self) -> None:
        relative = np.asarray(
            [[1.0, 0.4, 0.2, 0.1], [1.0, 0.5, 0.3, 0.2]],
            dtype=float,
        )
        changed = np.asarray(
            [[True, False, False, False], [True, True, False, False]],
            dtype=bool,
        )
        cert_steps = np.asarray([3, 3])
        tuned = tune_relative_thresholds(relative, changed, cert_steps, budget=4)
        self.assertIn("calibration", tuned["candidate_grid"])
        self.assertTrue((tuned["zero_flip_steps"] > 0).all())
        self.assertTrue((tuned["matched_mean_steps"] > 0).all())

    def test_peaceman_rachford_step_matches_released_dense_equations(self) -> None:
        state = torch.tensor([[0.2, 0.7]], dtype=torch.float64)
        auxiliary = torch.tensor([[0.1, -0.4]], dtype=torch.float64)
        bias = torch.tensor([[0.3, -0.2]], dtype=torch.float64)
        inverse = torch.tensor(
            [[0.6, 0.1], [-0.2, 0.8]], dtype=torch.float64
        )
        half_auxiliary = 2 * state - auxiliary
        half_state = (half_auxiliary + bias) @ inverse.T
        expected_auxiliary = 2 * half_state - half_auxiliary
        expected_state = torch.relu(expected_auxiliary)

        actual_state, actual_auxiliary = peaceman_rachford_step(
            state, auxiliary, bias, inverse
        )
        torch.testing.assert_close(actual_auxiliary, expected_auxiliary)
        torch.testing.assert_close(actual_state, expected_state)

    def test_one_step_verifier_accepts_exact_pr_candidates(self) -> None:
        inputs = torch.tensor([[2.0], [-2.0]], dtype=torch.float64)
        labels = torch.tensor([0, 1])
        operator = torch.zeros((2, 2), dtype=torch.float64)
        alpha = 0.5
        damped_operator = (1 - alpha) * torch.eye(2, dtype=torch.float64)
        pr_inverse = 0.5 * torch.eye(2, dtype=torch.float64)
        input_weight = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
        input_bias = torch.zeros(2, dtype=torch.float64)
        output_weight = torch.eye(2, dtype=torch.float64)
        output_bias = torch.zeros(2, dtype=torch.float64)
        pair_lipschitz = (
            output_weight.unsqueeze(0) - output_weight.unsqueeze(1)
        ).norm(dim=-1)
        pair_lipschitz.fill_diagonal_(float("inf"))

        result = evaluate_pr_candidates(
            inputs,
            labels,
            alpha=alpha,
            operator=operator,
            damped_operator=damped_operator,
            pr_inverse=pr_inverse,
            input_weight=input_weight,
            input_bias=input_bias,
            output_weight=output_weight,
            output_bias=output_bias,
            pair_lipschitz=pair_lipschitz,
            radius_factor=1.0,
            batch_size=1,
            max_iter=3,
        )
        np.testing.assert_array_equal(result["verifier_steps"], [1, 1])
        np.testing.assert_array_equal(result["verifier_predictions"], [0, 1])
        np.testing.assert_array_equal(result["relative_steps"], [2, 2])
        np.testing.assert_array_equal(result["relative_predictions"], [0, 1])

    def test_candidate_summary_uses_common_reference_predictions(self) -> None:
        summary = summarise_candidate_rule(
            steps=np.asarray([2, 5, -1]),
            stopped_predictions=np.asarray([0, 2, -1]),
            labels=np.asarray([0, 1, 2]),
            reference_predictions=np.asarray([0, 1, 2]),
        )
        self.assertEqual(summary["coverage"], 2 / 3)
        self.assertEqual(summary["step_300_reference_differences"], 1)
        self.assertEqual(summary["accuracy_at_stop"], 0.5)

    def test_spectral_enclosure_exposes_both_upper_routes(self) -> None:
        matrix = torch.diag(torch.tensor([0.9, 0.4], dtype=torch.float64))
        enclosure = sigma_max_enclosure(matrix)
        routes = [enclosure.schur_upper]
        if enclosure.svd_residual_upper is not None:
            routes.append(enclosure.svd_residual_upper)
        self.assertEqual(enclosure.selected_upper, min(routes))
        self.assertIn(enclosure.selected_route, {"schur", "svd_residual"})
        self.assertGreaterEqual(enclosure.selected_upper, 0.9)
        self.assertEqual(sigma_max_upper(matrix), enclosure.selected_upper)


if __name__ == "__main__":
    unittest.main()
