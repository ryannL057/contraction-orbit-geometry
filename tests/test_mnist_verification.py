"""The replay checker must reject changed results and inconsistent timing records."""

import copy
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import mnist_verification
import numpy as np
from release_files import ROOT, ReleaseError
from reproduce_mnist import prepare_workspace, programs, run


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "supplement"
        self.source.mkdir()
        (self.source / "program.py").write_text('print("original program")\n')
        (self.source / "artifacts").mkdir()
        (self.source / "artifacts" / "old.json").write_text('{"old": true}')

    def test_existing_output_is_preserved_and_rejected(self):
        destination = self.root / "result"
        destination.mkdir()
        marker = destination / "my-result.txt"
        marker.write_text("keep this")
        with self.assertRaises((ReleaseError, FileExistsError)):
            prepare_workspace(self.source, destination)
        self.assertEqual(marker.read_text(), "keep this")

    def test_output_contains_original_code_but_no_archived_results(self):
        work = prepare_workspace(self.source, self.root / "new")
        self.assertEqual(
            (work / "program.py").read_bytes(), (self.source / "program.py").read_bytes()
        )
        self.assertEqual(list((work / "artifacts").iterdir()), [])
        self.assertTrue((self.source / "artifacts" / "old.json").is_file())

    def test_output_cannot_be_created_inside_the_supplement(self):
        with self.assertRaises(ReleaseError):
            prepare_workspace(self.source, self.source / "new")
        self.assertFalse((self.source / "new").exists())

    def test_the_plan_names_seven_published_programs(self):
        plan = programs(Path("network.pt"), Path("data"), Path("traces.npz"), threads=4)
        self.assertEqual(len(plan), 7)
        for script, _ in plan:
            self.assertTrue((ROOT / "supplement" / script).is_file(), script)

    def test_the_report_records_exit_code_and_no_local_path(self):
        (self.root / "fail.py").write_text("import sys; print(sys.argv[1]); sys.exit(3)")
        log = self.root / "fail.log"
        result = run("fail.py", [str(ROOT / "data")], self.root, log, {})
        self.assertEqual((result["exit_code"], result["arguments"]), (3, ["data"]))
        self.assertEqual(log.read_text().strip(), str(ROOT / "data"))


class NumericalVerificationTests(unittest.TestCase):
    def record(self, name):
        return json.loads((ROOT / "supplement/artifacts" / name).read_text())

    def test_changed_stopping_result_is_rejected(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["rules"]["operator_enclosed_picard_test"]["later_changed"] = 1
        with self.assertRaisesRegex(ReleaseError, "later_changed"):
            mnist_verification.compare_record(name, original, changed)

    def test_missing_scientific_field_is_rejected(self):
        name = "mondeq_window_certification.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        del changed["results"]
        with self.assertRaises(ReleaseError):
            mnist_verification.compare_record(name, original, changed)

    def test_improved_window_replay_error_is_accepted(self):
        name = "mondeq_window_certification.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["trajectory_consistency"]["max_absolute_increment_gap"] = 0.0
        changed["trajectory_consistency"][
            "max_relative_increment_gap_where_archived_d_at_least_1e-10"
        ] = 0.0
        changed["closed_form_check"]["max_abs_difference_to_theta_grid"] = 0.0
        mnist_verification.compare_record(name, original, changed)

    def test_excessive_window_replay_error_is_rejected(self):
        name = "mondeq_window_certification.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["trajectory_consistency"]["max_absolute_increment_gap"] = 1e-5
        with self.assertRaisesRegex(ReleaseError, "increment_gap"):
            mnist_verification.compare_record(name, original, changed)

    def test_headline_counts_have_no_tolerance(self):
        name = "mondeq_window_certification.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["results"]["3"]["first_step_gain"]["images_earlier"] -= 1
        with self.assertRaisesRegex(ReleaseError, "images_earlier"):
            mnist_verification.compare_record(name, original, changed)

    def test_rounding_noise_may_move_a_few_late_pairs(self):
        name = "mondeq_window_certification.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["cosines"]["pairs_with_d_above_floor"] -= 171
        changed["results"]["3"]["pairwise_by_cosine_bin"][3]["pairs"] -= 182
        mnist_verification.compare_record(name, original, changed)

    def test_a_real_change_in_the_pair_statistics_is_rejected(self):
        name = "mondeq_window_certification.json"
        original = self.record(name)
        for field, change in [("pairs", -100_000), ("exact_certified_share", -0.01)]:
            changed = copy.deepcopy(original)
            changed["results"]["3"]["pairwise_by_cosine_bin"][3][field] += change
            with self.assertRaisesRegex(ReleaseError, field):
                mnist_verification.compare_record(name, original, changed)

    def test_new_hardware_seconds_are_allowed_when_statistics_agree(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        for group in ["setup_timing_seconds", "online_in_memory_solver_timing_seconds"]:
            for row in changed[group].values():
                row["raw"] = [2 * value for value in row["raw"]]
                for key in ["median", "p25", "p75"]:
                    row[key] *= 2
        for key in ["setup_median_seconds", "online_savings_per_workload_seconds"]:
            changed["setup_break_even"][key] *= 2
        mnist_verification.compare_record(name, original, changed)
        mnist_verification.validate_timings(name, original, changed)

    def test_empty_online_rounds_cannot_pass(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["online_in_memory_solver_timing_seconds"]["reference_300"]["raw"] = []
        with self.assertRaisesRegex(ReleaseError, "raw|round"):
            mnist_verification.validate_timings(name, original, changed)

    def test_invented_median_cannot_pass(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["online_in_memory_solver_timing_seconds"]["reference_300"]["median"] *= 2
        with self.assertRaisesRegex(ReleaseError, "median"):
            mnist_verification.validate_timings(name, original, changed)

    def test_forged_paired_round_is_rejected(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["direct_paired_speedups"]["picard_test_vs_damped_relative"]["raw"][0] *= 2
        with self.assertRaisesRegex(ReleaseError, "paired|raw"):
            mnist_verification.validate_timings(name, original, changed)

    def test_inconsistent_break_even_is_rejected(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["setup_break_even"]["workloads"] *= 2
        with self.assertRaisesRegex(ReleaseError, "workloads|break_even"):
            mnist_verification.validate_timings(name, original, changed)

    def test_setup_total_cannot_be_shorter_than_its_components(self):
        name = "mondeq_mnist10k.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        total = changed["setup_timing_seconds"]["required_total"]
        total.update(raw=[0.001] * 10, median=0.001, p25=0.001, p75=0.001)
        amortization = changed["setup_break_even"]
        amortization["setup_median_seconds"] = 0.001
        amortization["workloads"] = 0.001 / amortization["online_savings_per_workload_seconds"]
        amortization["images"] = amortization["workloads"] * changed["n"]
        with self.assertRaisesRegex(ReleaseError, "setup|component"):
            mnist_verification.validate_timings(name, original, changed)

    def test_high_precision_fp64_bound_text_allows_rounding(self):
        name = "mondeq_spectral_high_precision.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["outward_upper"] = str(Decimal(changed["outward_upper"]) + Decimal("1e-15"))
        changed["upper_minus_high_precision"] = str(
            Decimal(changed["upper_minus_high_precision"]) + Decimal("1e-15")
        )
        mnist_verification.compare_record(name, original, changed)

    def test_singular_value_is_compared_as_a_number(self):
        name = "mondeq_spectral_high_precision.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        last_bits = Decimal("3e-18")
        changed["sigma_max"] = str(Decimal(original["sigma_max"]) + last_bits)
        changed["upper_minus_high_precision"] = str(
            Decimal(original["upper_minus_high_precision"]) - last_bits
        )
        mnist_verification.compare_record(name, original, changed)
        changed["sigma_max"] = str(Decimal(original["sigma_max"]) - Decimal("1e-9"))
        with self.assertRaisesRegex(ReleaseError, "sigma_max"):
            mnist_verification.compare_record(name, original, changed)

    def test_high_precision_value_must_remain_bracketed(self):
        name = "mondeq_spectral_high_precision.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["outward_upper"] = str(float(changed["sigma_max"]) - 1e-13)
        with self.assertRaises(ReleaseError):
            mnist_verification.compare_record(name, original, changed)

    def test_cached_endpoint_new_seconds_do_not_need_match_old_seconds(self):
        name = "mondeq_cached_endpoint.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        for group in ["primary_timing", "instrumented_timing"]:
            for row in changed[group].values():
                row["median"] *= 2
                for sample in row["raw"]:
                    for key in sample:
                        sample[key] *= 2
                for key in row.get("component_medians", {}):
                    row["component_medians"][key] *= 2
        mnist_verification.compare_record(name, original, changed)
        mnist_verification.validate_timings(name, original, changed)

    def test_negative_timing_sample_is_rejected(self):
        name = "mondeq_full_pair_endpoint.json"
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed["online_timing_seconds"]["norm_only"]["raw"][0] = -1.0
        with self.assertRaises(ReleaseError):
            mnist_verification.validate_timings(name, original, changed)

    def test_endpoint_generator_derived_field_is_accepted(self):
        name = "mondeq_full_pair_endpoint.json"
        original = self.record(name)
        generated = copy.deepcopy(original)
        generated["orthogonal_radius_ratio"] = 0.5255078462373287
        generated["aligned_radius_ratio"] = 0.05101569247465747
        mnist_verification.compare_record(name, original, generated)

    def test_endpoint_generator_derived_field_is_checked(self):
        name = "mondeq_full_pair_endpoint.json"
        original = self.record(name)
        generated = copy.deepcopy(original)
        generated["orthogonal_radius_ratio"] = 0.6
        generated["aligned_radius_ratio"] = 0.05101569247465747
        with self.assertRaises(ReleaseError):
            mnist_verification.compare_record(name, original, generated)

    def test_old_mislabeled_radius_cannot_pass_as_a_new_aligned_result(self):
        name = "mondeq_full_pair_endpoint.json"
        original = self.record(name)
        generated = copy.deepcopy(original)
        generated["orthogonal_radius_ratio"] = 0.5255078462373287
        with self.assertRaisesRegex(ReleaseError, "aligned_radius_ratio"):
            mnist_verification.compare_record(name, original, generated)

    def compare_arrays(self, original, changed):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "a.npz", Path(directory) / "b.npz"
            np.savez(first, **original)
            np.savez(second, **changed)
            return mnist_verification.compare_traces(first, second)

    def test_changed_discrete_prediction_is_rejected(self):
        with self.assertRaisesRegex(ReleaseError, "prediction"):
            self.compare_arrays(
                {"prediction": np.array([[1, 1, 2]])}, {"prediction": np.array([[1, 2, 2]])}
            )

    def test_small_fp64_rounding_is_allowed(self):
        self.compare_arrays({"d": np.array([[1.0, 0.5]])}, {"d": np.array([[1.0 + 1e-14, 0.5]])})

    def test_a_gap_above_both_limits_is_rejected(self):
        # The larger limit decides, and here both are 1e-12. Their sum would let this pass.
        with self.assertRaises(ReleaseError):
            self.compare_arrays({"d": np.array([0.01])}, {"d": np.array([0.01 + 1.6e-12])})

    def test_the_relative_limit_refers_to_the_larger_value_as_in_the_json_records(self):
        pair = 9999999999.5, 10000000000.5
        mnist_verification._compare(*pair, "record")
        self.compare_arrays(*({"d": np.array([value])} for value in pair))

    def test_nonfinite_trajectory_cannot_pass(self):
        finite = {"d": np.array([[1.0, 0.5]])}
        for value in (float("nan"), float("inf")):
            nonfinite = {"d": np.array([[1.0, value]])}
            for pair in [(finite, nonfinite), (nonfinite, finite), (nonfinite, nonfinite)]:
                with self.assertRaises(ReleaseError):
                    self.compare_arrays(*pair)


if __name__ == "__main__":
    unittest.main()
