"""The fixed witness verifier must reject infeasible or unseparated records."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch
from certify_rotation_counterexample import DEFAULT,verify


class RotationCertificateTests(unittest.TestCase):
    def test_fixed_certificate_passes(self):
        result=verify()
        self.assertTrue(result['verified'])
        self.assertEqual(len(result['all_pairwise_slacks']),15)
        self.assertEqual(result['positive_polynomial_degrees'],[10,20])

    def test_infeasible_coordinate_is_rejected(self):
        record=json.loads(DEFAULT.read_text())
        record['future_points'][0][0]='10'
        with patch.object(Path,'read_text',return_value=json.dumps(record)):
            with self.assertRaises(AssertionError): verify()

    def test_false_rotation_upper_bound_is_rejected(self):
        record=json.loads(DEFAULT.read_text())
        record['rotation_upper']='48/100'
        with patch.object(Path,'read_text',return_value=json.dumps(record)):
            with self.assertRaises(AssertionError): verify()


if __name__=='__main__': unittest.main()
