#!/usr/bin/env python3
"""Model-free proof checks: fixed certificates only, no numerical discovery.

Requires Python and SymPy (with its mpmath dependency), not NumPy, PyTorch,
MNIST, a checkpoint or a numerical optimizer. See THEOREM_VERIFICATION.md
for the distinction between exact checks and the remaining analytic arguments.
"""

import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
TESTS=('test_certificate_math.py','test_full_pair_math.py','test_two_step_math.py',
       'test_all_future_math.py','test_angular_math.py','test_phase_boundary.py',
       'test_symbolic_certificates.py','test_endpoint_revision.py',
       'test_rotation_certificate.py','test_reflection_counterexample.py',
       'test_decision_consequences.py')


def main():
    commands=[['-m','unittest','-v',*TESTS],['tail_lemmas.py'],
              ['certify_rotation_counterexample.py'],['reflection_counterexample.py'],
              ['verify_revision_details.py']]
    for args in commands:
        print('+',sys.executable,*args,flush=True)
        subprocess.run([sys.executable,*args],cwd=HERE,check=True)
    print('PASS: shipped symbolic identities, fixed rational certificates, '
          'closed-interval tail checks and both non-rotation witnesses. '
          'This is not a formal verification of every analytic argument.')


if __name__=='__main__': main()
