"""Reject changed science and invalid timing evidence without pinning old seconds."""

import copy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from artifact_utils import ROOT, ReleaseError


class ImplementationTest(unittest.TestCase):
    def implementation(self, name):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise
            self.fail(f"The {name} entry point has not been implemented")


class WorkspaceTests(ImplementationTest):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'artifact'
        self.source.mkdir()
        (self.source / 'program.py').write_text('print("original program")\n')
        (self.source / 'artifacts').mkdir()
        (self.source / 'artifacts' / 'old.json').write_text('{"old": true}')

    def test_existing_output_is_preserved_and_rejected(self):
        module = self.implementation('reproduce_mnist')
        destination = self.root / 'result'
        destination.mkdir()
        marker = destination / 'my-result.txt'
        marker.write_text('keep this')
        with self.assertRaises((ReleaseError, FileExistsError)):
            module.prepare_workspace(self.source, destination)
        self.assertEqual(marker.read_text(), 'keep this')

    def test_output_contains_original_code_but_no_archived_results(self):
        module = self.implementation('reproduce_mnist')
        work = module.prepare_workspace(self.source, self.root / 'new')
        self.assertEqual((work / 'program.py').read_bytes(),
                         (self.source / 'program.py').read_bytes())
        self.assertEqual(list((work / 'artifacts').iterdir()), [])
        self.assertTrue((self.source / 'artifacts' / 'old.json').is_file())

    def test_output_cannot_be_created_inside_the_frozen_artifact(self):
        module = self.implementation('reproduce_mnist')
        with self.assertRaises(ReleaseError):
            module.prepare_workspace(self.source, self.source / 'new')
        self.assertFalse((self.source / 'new').exists())


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires numerical dependencies')
class NumericalVerificationTests(ImplementationTest):
    def record(self, name):
        return json.loads((ROOT / 'artifact/artifacts' / name).read_text())

    def checker(self):
        return self.implementation('mnist_verification')

    def test_changed_stopping_result_is_rejected(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['rules']['operator_enclosed_picard_test']['later_changed'] = 1
        with self.assertRaisesRegex(ReleaseError, 'later_changed'):
            self.checker().compare_record(name, original, changed)

    def test_missing_scientific_field_is_rejected(self):
        name = 'mondeq_window_certification.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        del changed['results']
        with self.assertRaises(ReleaseError):
            self.checker().compare_record(name, original, changed)

    def test_improved_window_replay_error_is_accepted(self):
        name = 'mondeq_window_certification.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['trajectory_consistency']['max_absolute_increment_gap'] = 0.0
        changed['trajectory_consistency']['max_relative_increment_gap_where_archived_d_at_least_1e-10'] = 0.0
        changed['closed_form_check']['max_abs_difference_to_theta_grid'] = 0.0
        self.checker().compare_record(name, original, changed)

    def test_excessive_window_replay_error_is_rejected(self):
        name = 'mondeq_window_certification.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['trajectory_consistency']['max_absolute_increment_gap'] = 1e-5
        with self.assertRaisesRegex(ReleaseError, 'increment_gap'):
            self.checker().compare_record(name, original, changed)

    def test_new_hardware_seconds_are_allowed_when_statistics_agree(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        for group in ['setup_timing_seconds', 'online_in_memory_solver_timing_seconds']:
            for row in changed[group].values():
                row['raw'] = [2 * value for value in row['raw']]
                for key in ['median', 'p25', 'p75']:
                    row[key] *= 2
        for key in ['setup_median_seconds', 'online_savings_per_workload_seconds']:
            changed['setup_break_even'][key] *= 2
        self.checker().compare_record(name, original, changed)
        self.checker().validate_timings(name, original, changed)

    def test_empty_online_rounds_cannot_pass(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['online_in_memory_solver_timing_seconds']['reference_300']['raw'] = []
        with self.assertRaisesRegex(ReleaseError, 'raw|round'):
            self.checker().validate_timings(name, original, changed)

    def test_invented_median_cannot_pass(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['online_in_memory_solver_timing_seconds']['reference_300']['median'] *= 2
        with self.assertRaisesRegex(ReleaseError, 'median'):
            self.checker().validate_timings(name, original, changed)

    def test_forged_paired_round_is_rejected(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['direct_paired_speedups']['picard_test_vs_damped_relative']['raw'][0] *= 2
        with self.assertRaisesRegex(ReleaseError, 'paired|raw'):
            self.checker().validate_timings(name, original, changed)

    def test_inconsistent_break_even_is_rejected(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['setup_break_even']['workloads'] *= 2
        with self.assertRaisesRegex(ReleaseError, 'workloads|break_even'):
            self.checker().validate_timings(name, original, changed)

    def test_setup_total_cannot_be_shorter_than_its_components(self):
        name = 'mondeq_mnist10k.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        total = changed['setup_timing_seconds']['required_total']
        total.update(raw=[0.001] * 10, median=0.001, p25=0.001, p75=0.001)
        amortization = changed['setup_break_even']
        amortization['setup_median_seconds'] = 0.001
        amortization['workloads'] = 0.001 / amortization['online_savings_per_workload_seconds']
        amortization['images'] = amortization['workloads'] * changed['n']
        with self.assertRaisesRegex(ReleaseError, 'setup|component'):
            self.checker().validate_timings(name, original, changed)

    def test_high_precision_fp64_bound_text_allows_rounding(self):
        from decimal import Decimal
        name = 'mondeq_spectral_high_precision.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['outward_upper'] = str(Decimal(changed['outward_upper']) + Decimal('1e-15'))
        changed['upper_minus_high_precision'] = str(Decimal(changed['upper_minus_high_precision']) + Decimal('1e-15'))
        self.checker().compare_record(name, original, changed)

    def test_high_precision_value_must_remain_bracketed(self):
        name = 'mondeq_spectral_high_precision.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['outward_upper'] = str(float(changed['sigma_max']) - 1e-13)
        with self.assertRaises(ReleaseError):
            self.checker().compare_record(name, original, changed)

    def test_cached_endpoint_new_seconds_do_not_need_match_old_seconds(self):
        name = 'mondeq_cached_endpoint.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        for group in ['primary_timing', 'instrumented_timing']:
            for row in changed[group].values():
                row['median'] *= 2
                for sample in row['raw']:
                    for key in sample:
                        sample[key] *= 2
                for key in row.get('component_medians', {}):
                    row['component_medians'][key] *= 2
        self.checker().compare_record(name, original, changed)
        self.checker().validate_timings(name, original, changed)

    def test_negative_timing_sample_is_rejected(self):
        name = 'mondeq_full_pair_endpoint.json'
        original = self.record(name)
        changed = copy.deepcopy(original)
        changed['online_timing_seconds']['norm_only']['raw'][0] = -1.0
        with self.assertRaises(ReleaseError):
            self.checker().validate_timings(name, original, changed)

    def test_endpoint_generator_derived_field_is_accepted(self):
        name = 'mondeq_full_pair_endpoint.json'
        original = self.record(name)
        generated = copy.deepcopy(original)
        generated['orthogonal_radius_ratio'] = 0.5255078462373287
        generated['aligned_radius_ratio'] = 0.05101569247465747
        self.checker().compare_record(name, original, generated)

    def test_endpoint_generator_derived_field_is_checked(self):
        name = 'mondeq_full_pair_endpoint.json'
        original = self.record(name)
        generated = copy.deepcopy(original)
        generated['orthogonal_radius_ratio'] = 0.6
        generated['aligned_radius_ratio'] = 0.05101569247465747
        with self.assertRaises(ReleaseError):
            self.checker().compare_record(name, original, generated)

    def test_old_mislabeled_radius_cannot_pass_as_a_new_aligned_result(self):
        name = 'mondeq_full_pair_endpoint.json'
        original = self.record(name)
        generated = copy.deepcopy(original)
        generated['orthogonal_radius_ratio'] = 0.5255078462373287
        with self.assertRaisesRegex(ReleaseError, 'aligned_radius_ratio'):
            self.checker().compare_record(name, original, generated)

    def compare_arrays(self, original, changed):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / 'a.npz', Path(directory) / 'b.npz'
            np.savez(first, **original)
            np.savez(second, **changed)
            return self.checker().compare_traces(first, second)

    def test_changed_discrete_prediction_is_rejected(self):
        import numpy as np
        with self.assertRaisesRegex(ReleaseError, 'prediction'):
            self.compare_arrays({'prediction': np.array([[1, 1, 2]])},
                                {'prediction': np.array([[1, 2, 2]])})

    def test_small_fp64_rounding_is_allowed(self):
        import numpy as np
        self.compare_arrays({'d': np.array([[1., 0.5]])},
                            {'d': np.array([[1. + 1e-14, 0.5]])})

    def test_nonfinite_trajectory_cannot_pass(self):
        import numpy as np
        with self.assertRaises(ReleaseError):
            self.compare_arrays({'d': np.array([[1., 0.5]])},
                                {'d': np.array([[1., float('nan')]])})


if __name__ == '__main__':
    unittest.main()
