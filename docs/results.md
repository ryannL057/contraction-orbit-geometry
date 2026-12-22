# Paper results and their checks

*F* is a map with Lipschitz constant at most *q* < 1 in the Euclidean norm, in dimension two or higher unless stated. One step from *u* to *v* = *F*(*u*) has been observed, and distances are in units of its length. For a unit vector *a*, *c* is the cosine between *a* and that step. A result "at *c*" bounds how far the later iterates can move against *a*, so *c* = 1 means straight back.

Files without a folder are in [`supplement/`](../supplement). Document S1 is the paper's [supplementary PDF](https://github.com/ryannL057/contraction-orbit-geometry/releases/download/v1.0.0/mathematics-4594306-supplementary-material.pdf).

## Theorems

| Result | Statement | Check |
| --- | --- | --- |
| Theorem 1<br>Section 3 | At *c* = 1, the second next iterate moves by at most *q*(1 + *q*)/(1 + 2*q*) for *q* ≤ 1/2 and *q*² + 1/8 for *q* ≥ 1/2. For *q* < 1/2 only a nonlinear map gets this far; for *q* > 1/2 it takes two dimensions. | [`test_two_step_math.py`](../supplement/test_two_step_math.py)<br>[`test_symbolic_certificates.py`](../supplement/test_symbolic_certificates.py) |
| Theorem 2<br>Section 4, Appendix A | The exact maximum at every *c*, for the second iterate when *q* ≥ 1/2 and the third when *q* ≥ 4/5. Planar rotations attain it, and for −1 < *c* < 1 the extremal states are unique. | [`contraction_orbits/supports.py`](../contraction_orbits/supports.py)<br>[`tests/test_supports.py`](../tests/test_supports.py)<br>[`test_symbolic_certificates.py`](../supplement/test_symbolic_certificates.py) |
| Theorem 3<br>Section 5, Appendix B | At *c* = 1, no later iterate moves further than *q*, the maximum for the next one, exactly when *q* ≤ *q*† ≈ 0.85316953. For every larger *q*, a planar affine map moves the third iterate further. | [`contraction_orbits/threshold.py`](../contraction_orbits/threshold.py)<br>[`test_all_future_math.py`](../supplement/test_all_future_math.py) |
| Theorem 4<br>Section 5, Appendix C | For 1/2 ≤ *q* ≤ 1067/1250 and 22/27 ≤ *c* ≤ 1, no later iterate moves further than *q* exactly when the second and third values of the rotation formula are at most *q*. The proof is computer-assisted: seven rational certificates, and polynomial signs up to degree 56 settled by exact root counts. | [`test_phase_boundary.py`](../supplement/test_phase_boundary.py)<br>[`tail_lemmas.py`](../supplement/tail_lemmas.py) |
| Theorem 5<br>Section 5, Appendix A | For 4/5 ≤ *q* ≤ 83/100 and 199/200 ≤ *c* ≤ 1, the largest move over the entire future is the largest over the next three iterates. Each of the three gives the maximum for some *q* and *c*. | [`test_angular_math.py`](../supplement/test_angular_math.py) |

Two counterexamples show that rotations are not always the worst case. At *q* = 2/5 and *c* = 9/10, a planar reflection beats every scaled rotation at the third iterate (Section 4, [`reflection_counterexample.py`](../supplement/reflection_counterexample.py)). At *q* = 11/20 and *c* = 7/10, an explicit trajectory with rational coordinates does so at the fifth (Document S1, [`certify_rotation_counterexample.py`](../supplement/certify_rotation_counterexample.py)).

## Experiments

| Result | Check |
| --- | --- |
| Section 6 and Document S1. The exact three-step bound certifies the class of a released monDEQ at iteration 8.538 on average, the classical bound at 9.435. It is earlier on 8,926 of 10,000 test images and never later. | [`examples/mondeq_window.py`](../examples/mondeq_window.py)<br>[`measure_window_certification.py`](../supplement/measure_window_certification.py) |
| Document S1. Classical stopping rules on the same network, with timings. | [`reproduce_mondeq_mnist.py`](../supplement/reproduce_mondeq_mnist.py)<br>[`measure_full_pair_rule.py`](../supplement/measure_full_pair_rule.py)<br>[`measure_cached_endpoint.py`](../supplement/measure_cached_endpoint.py) |
| Document S1. Classical stopping rules for value iteration, in exact rational arithmetic. | [`reproduce_value_iteration.py`](../supplement/reproduce_value_iteration.py) |

`python scripts/verify_supplement.py` runs every theorem check in `supplement/`. That folder's own [theorem map](../supplement/THEOREM_VERIFICATION.md) lists the certificates in full.

## What the checks establish

The theorem programs in `supplement/` and [`contraction_orbits/threshold.py`](../contraction_orbits/threshold.py) verify identities, certificates and comparisons in exact arithmetic. The arguments that connect them, such as monotonicity in *q* and *c* and the extension of finitely many points to a global map, are proofs in the paper and are not machine-checked. [`tests/test_supports.py`](../tests/test_supports.py) compares the formulas of Theorem 2 with a numerical search and with random nonlinear contractions. The network experiments run in double precision. The main study in `supplement/` proves its constant *q* for the matrix that it stores. The archived three-step comparison builds this matrix again, with other last digits, and checks *q* only by a floating-point singular value decomposition. The version in this repository, [`contraction_orbits/mondeq.py`](../contraction_orbits/mondeq.py), proves *q* with integers for the matrix that it uses, and [its example](../examples/mondeq_window.py) finds the same counts.
