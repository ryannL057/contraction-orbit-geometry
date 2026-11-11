"""Audit Mathematics manuscript claims against versioned local artifacts."""

from __future__ import annotations

import argparse
import json
import csv
import math
import hashlib
import re
from fractions import Fraction
from pathlib import Path

import numpy as np

from reproduce_mondeq_mnist import (
    future_change_mask,
    summarise_candidate_rule,
    summarise_rule,
)
from reproduce_value_iteration import build_gridworld, reproduce, verify_artifact


HERE = Path(__file__).resolve().parent


def read_json(name: str) -> dict:
    with (HERE / "artifacts" / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def get(record: dict, path: str):
    value = record
    for key in path.split("|"):
        value = value[key]
    return value


def check(record: dict, path: str, expected, tolerance: float = 0.0) -> None:
    actual = get(record, path)
    if isinstance(expected, float):
        absolute = max(1e-15, abs(expected) * tolerance)
        passed = math.isclose(actual, expected, rel_tol=tolerance, abs_tol=absolute)
    else:
        passed = actual == expected
    if not passed:
        raise AssertionError(f"{path}: manuscript={expected!r}, artifact={actual!r}")


def audited_source(name: str) -> str:
    """Read a source together with the Document S1 or appendix files that carry its evidence."""
    companions = {
        "app_b.tex": ("supp_baseline_proofs.tex", "supp_application_details.tex"),
        "body_curve.tex": ("app_curve.tex", "supp_directional_extensions.tex"),
        "body_rotation_failure.tex": ("supp_directional_extensions.tex",),
        "body_angular_finite.tex": ("app_angular.tex",),
    }
    return "\n".join((HERE / part).read_text(encoding="utf-8")
                     for part in (name, *companions.get(name, ())))


def require_fragments(name: str, fragments: tuple[str, ...]) -> str:
    """Read one manuscript file and verify its audited prose and table fragments."""

    text = audited_source(name)
    normalised = re.sub(r"\s+", " ", text)
    missing = [
        fragment
        for fragment in fragments
        if re.sub(r"\s+", " ", fragment) not in normalised
    ]
    if missing:
        raise AssertionError(f"{name}: audited manuscript fragments missing: {missing}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--english-only", action="store_true",
        help="audit the English claims and all numerical evidence",
    )
    args = parser.parse_args()

    def include_source(name: str) -> bool:
        return not (args.english_only and name.startswith("zh_"))

    run = read_json("mondeq_mnist10k.json")
    if run["schema_version"] != 4:
        raise AssertionError("obsolete monDEQ artifact schema")
    if run["checkpoint_sha256"] != "3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2":
        raise AssertionError("checkpoint digest drift")
    if run["q_reported_upward_12dp"] < run["q_upper"]:
        raise AssertionError("reported contraction factor is not an upper decimal")
    if not run["calibration"]["test_disjoint"]:
        raise AssertionError("calibration and test split are not separated")
    if run["calibration"]["training_independent"]:
        raise AssertionError("calibration data are incorrectly claimed training-independent")
    visible_artifact_keys = (
        list(run["rules"])
        + list(run["online_in_memory_solver_timing_seconds"])
        + list(run["trace_kernel_timing_seconds"])
    )
    if any("certificate" in key for key in visible_artifact_keys):
        raise AssertionError("ambiguous monDEQ certificate key remains in artifact")
    canonical_timing_environment = (
        run.get("environment", {}).get("cpu")
        == "Intel(R) Core(TM) i9-14900K"
        and run.get("environment", {}).get("torch_num_threads") == 24
    )

    claims = (
        ("n", 10_000, 0.0),
        ("q_reported_upward_12dp", 0.902921159332, 0.0),
        ("accuracy_at_horizon", 0.9819, 1e-12),
        ("rules|operator_enclosed_picard_test|coverage", 1.0, 0.0),
        ("rules|operator_enclosed_picard_test|mean", 15.2159, 1e-12),
        ("rules|operator_enclosed_picard_test|median", 15.0, 0.0),
        ("rules|operator_enclosed_picard_test|p90", 18.0, 0.0),
        ("rules|operator_enclosed_picard_test|p99", 27.0, 0.0),
        ("rules|operator_enclosed_picard_test|max", 52, 0.0),
        ("rules|operator_enclosed_picard_test|later_changed", 0, 0.0),
        ("rules|operator_enclosed_picard_test|accuracy_at_stop", 0.9819, 1e-12),
        ("rules|damped_picard_released_relative_1e-5|mean", 50.5067, 1e-12),
        ("rules|damped_picard_released_relative_1e-5|median", 50.0, 0.0),
        ("rules|damped_picard_released_relative_1e-5|later_changed", 0, 0.0),
        ("rules|pr_candidate_operator_enclosed_test|mean", 5.1014, 1e-12),
        ("rules|pr_candidate_operator_enclosed_test|median", 5.0, 0.0),
        ("rules|pr_candidate_operator_enclosed_test|p90", 6.0, 0.0),
        ("rules|pr_candidate_operator_enclosed_test|p99", 9.0, 0.0),
        ("rules|pr_candidate_operator_enclosed_test|max", 16, 0.0),
        ("rules|pr_candidate_operator_enclosed_test|step_300_reference_differences", 0, 0.0),
        ("rules|pr_released_relative_1e-5|mean", 18.649, 1e-12),
        ("rules|pr_released_relative_1e-5|median", 19.0, 0.0),
        ("rules|pr_released_relative_1e-5|step_300_reference_differences", 0, 0.0),
        ("calibration|zero_flip_threshold", 0.011019074919845115, 1e-14),
        ("calibration|matched_mean_threshold", 0.015134147391375303, 1e-14),
        ("rules|calibration_zero_flip_relative|mean", 16.3417, 1e-12),
        ("rules|calibration_zero_flip_relative|later_changed", 19, 0.0),
        ("rules|calibration_matched_mean_relative|mean", 14.8622, 1e-12),
        ("rules|calibration_matched_mean_relative|later_changed", 24, 0.0),
        ("rules|prediction_stable_5|later_changed", 448, 0.0),
        ("rules|absolute_0.01|later_changed", 1, 0.0),
        ("rules|absolute_0.001|later_changed", 0, 0.0),
        ("rules|absolute_0.0001|coverage", 1.0, 0.0),
        ("rules|absolute_0.0001|mean", 55.7089, 1e-12),
        ("rules|absolute_0.0001|later_changed", 0, 0.0),
        ("qstar_contribution|median_margin_growth_from_step_2", 3.9504, 5e-5),
        ("qstar_contribution|median_increment_decrease_from_step_2", 12.1487, 5e-5),
        ("qstar_contribution|median_margin_to_increment_ratio_growth_from_step_2", 51.6707, 5e-5),
        ("radius_over_realised_tail|min", 2.35, 0.005),
        ("radius_over_realised_tail|mean", 2.76, 0.005),
        ("radius_over_realised_tail|median", 2.75, 0.005),
        ("radius_over_realised_tail|p90", 2.93, 0.005),
        ("radius_over_realised_tail|p99", 3.12, 0.005),
        ("radius_over_realised_tail|max", 3.42, 0.005),
        ("setup_timing_seconds|required_total|median", 0.14731, 0.03),
        ("setup_timing_seconds|alpha_grid_outward_enclosure|median", 0.14634, 0.03),
        ("setup_timing_seconds|pr_inverse_factorisation|median", 0.0001360, 0.10),
        ("setup_break_even|workloads", 0.985, 0.04),
        ("setup_break_even|images", 9_848.0, 0.04),
        ("online_in_memory_solver_timing_seconds|reference_300|median", 0.24627, 0.03),
        ("online_in_memory_solver_timing_seconds|operator_enclosed_picard_test|median", 0.09669, 0.03),
        ("online_in_memory_solver_timing_seconds|operator_enclosed_picard_test|speedup_vs_reference_300", 2.55, 0.03),
        ("online_in_memory_solver_timing_seconds|damped_picard_released_relative_1e-5|median", 0.13003, 0.03),
        ("online_in_memory_solver_timing_seconds|damped_picard_released_relative_1e-5|speedup_vs_reference_300", 1.89, 0.03),
        ("online_in_memory_solver_timing_seconds|pr_candidate_operator_enclosed_test|median", 0.05394, 0.03),
        ("online_in_memory_solver_timing_seconds|pr_candidate_operator_enclosed_test|speedup_vs_reference_300", 4.56, 0.03),
        ("online_in_memory_solver_timing_seconds|pr_released_relative_1e-5|median", 0.08902, 0.03),
        ("online_in_memory_solver_timing_seconds|pr_released_relative_1e-5|speedup_vs_reference_300", 2.77, 0.03),
        ("direct_paired_speedups|picard_test_vs_damped_relative|median", 1.34, 0.03),
        ("direct_paired_speedups|pr_verifier_vs_pr_relative|median", 1.65, 0.03),
    )
    for path, expected, tolerance in claims:
        is_observational_timing = path.startswith(
            (
                "setup_timing_seconds|",
                "setup_break_even|",
                "online_in_memory_solver_timing_seconds|",
                "direct_paired_speedups|",
            )
        )
        if is_observational_timing and not canonical_timing_environment:
            continue
        check(run, path, expected, tolerance)

    alpha_grid_path = HERE / "artifacts" / "mondeq_alpha_grid.csv"
    alpha_grid_digest = hashlib.sha256(alpha_grid_path.read_bytes()).hexdigest()
    if alpha_grid_digest != run["alpha_selection"]["grid_csv_sha256"]:
        raise AssertionError("alpha-grid digest drift")
    if run["alpha_selection"]["selected_index_zero_based"] != 30:
        raise AssertionError("alpha selector drift")
    with alpha_grid_path.open(newline="", encoding="utf-8") as handle:
        alpha_rows = list(csv.DictReader(handle))
    selected_rows = [row for row in alpha_rows if row["selected"] == "True"]
    if len(alpha_rows) != 197 or len(selected_rows) != 1:
        raise AssertionError("alpha-grid row or selection count drift")
    selected_row = selected_rows[0]
    if int(selected_row["index"]) != 30:
        raise AssertionError("archived selected alpha index drift")
    selected_pair = (
        float(selected_row["q_selected_upper"]),
        float(selected_row["alpha"]),
    )
    if selected_pair != min(
        (float(row["q_selected_upper"]), float(row["alpha"]))
        for row in alpha_rows
    ):
        raise AssertionError("archived alpha does not implement the declared selector")
    for row in alpha_rows:
        routes = [float(row["q_schur_upper"])]
        if row["q_svd_residual_upper"]:
            routes.append(float(row["q_svd_residual_upper"]))
        if float(row["q_selected_upper"]) != min(routes):
            raise AssertionError("archived spectral routes do not intersect correctly")
        expected_route = (
            "schur" if routes[0] == min(routes) else "svd_residual"
        )
        if row["selected_route"] != expected_route:
            raise AssertionError("archived spectral-route label drift")
    for stage, summary in run["setup_timing_seconds"].items():
        if len(summary["raw"]) != run["setup_timing_protocol"]["repeats"]:
            raise AssertionError(f"setup timing repeat drift: {stage}")
    required_total = run["setup_timing_seconds"]["required_total"]["median"]
    if required_total < run["setup_timing_seconds"]["alpha_grid_outward_enclosure"]["median"]:
        raise AssertionError("full setup timing is below its enclosure component")
    online = run["online_in_memory_solver_timing_seconds"]
    saving = (
        online["reference_300"]["median"]
        - online["operator_enclosed_picard_test"]["median"]
    )
    expected_workloads = required_total / saving
    if not math.isclose(expected_workloads, run["setup_break_even"]["workloads"], rel_tol=1e-14):
        raise AssertionError("setup break-even arithmetic drift")

    traces = np.load(HERE / "artifacts" / "mondeq_mnist10k_traces.npz")
    required_trace_keys = {
        "d", "relative_original", "margin", "qstar", "changed", "prediction",
        "labels", "t_operator_enclosed_picard_test",
        "t_damped_picard_released_relative_1e-5",
        "t_pr_candidate_operator_enclosed_test",
        "prediction_pr_candidate_operator_enclosed_test",
        "t_pr_released_relative_1e-5",
        "prediction_pr_released_relative_1e-5",
        "t_calibration_zero_flip_relative",
        "t_calibration_matched_mean_relative", "t_prediction_stable_3", "t_prediction_stable_5",
    }
    missing_trace_keys = required_trace_keys - set(traces.files)
    if missing_trace_keys:
        raise AssertionError(f"missing trace arrays: {sorted(missing_trace_keys)}")
    expected_trace_shape = (run["n"], run["horizon"])
    for key in ("d", "relative_original", "margin", "qstar", "changed", "prediction"):
        if traces[key].shape != expected_trace_shape:
            raise AssertionError(
                f"trace shape drift for {key}: {traces[key].shape} != {expected_trace_shape}"
            )
    recomputed_changed = future_change_mask(traces["prediction"])
    if not np.array_equal(recomputed_changed, traces["changed"]):
        raise AssertionError("archived future-change mask does not match predictions")
    if float((traces["prediction"][:, -1] == traces["labels"]).mean()) != run["accuracy_at_horizon"]:
        raise AssertionError("horizon accuracy does not match archived predictions")
    candidate_rules = {
        "pr_candidate_operator_enclosed_test",
        "pr_released_relative_1e-5",
    }
    for rule_name, archived_summary in run["rules"].items():
        key = f"t_{rule_name}"
        if key not in traces.files:
            raise AssertionError(f"missing release-step trace for {rule_name}")
        if rule_name in candidate_rules:
            recomputed_summary = summarise_candidate_rule(
                traces[key],
                traces[f"prediction_{rule_name}"],
                traces["labels"],
                traces["prediction"][:, -1],
            )
        else:
            recomputed_summary = summarise_rule(
                traces[key],
                traces["changed"],
                traces["prediction"],
                traces["labels"],
            )
        for field, archived_value in archived_summary.items():
            value = recomputed_summary[field]
            if isinstance(value, float):
                if not math.isclose(value, archived_value, rel_tol=1e-14, abs_tol=1e-14):
                    raise AssertionError(f"rule summary drift: {rule_name}.{field}")
            elif value != archived_value:
                raise AssertionError(f"rule summary drift: {rule_name}.{field}")
    q_upper = float(traces["q"][0])
    crossing = traces["qstar"] > q_upper
    first_crossing = crossing.argmax(axis=1) + 1
    if not crossing.any(axis=1).all() or not np.array_equal(
        first_crossing, traces["t_operator_enclosed_picard_test"]
    ):
        raise AssertionError("q-star crossing and Picard-test steps disagree")

    qstar = read_json("mondeq_qstar_10k.json")
    check(qstar, "fraction_above_q_upper_at_15", 0.7001, 1e-12)
    check(qstar, "fraction_above_q_upper_at_20", 0.9531, 1e-12)
    check(qstar, "fraction_above_q_upper_at_52", 1.0, 0.0)

    spectral = read_json("mondeq_spectral_high_precision.json")
    if not spectral["bracketed"] or spectral["damped_operator_sha256"] != run["damped_operator_sha256"]:
        raise AssertionError("high-precision spectral cross-check drift")
    if spectral.get("elapsed_seconds_observational", 0) <= 0:
        raise AssertionError("high-precision diagnostic timing is missing")
    high_precision = float(spectral["sigma_max"])
    enclosure = run["spectral_enclosure"]
    if not (
        enclosure["rayleigh_lower"]
        <= high_precision
        <= enclosure["selected_upper"]
    ):
        raise AssertionError("high-precision value is outside the archived bracket")
    routes = [enclosure["schur_upper"]]
    if enclosure["svd_residual_upper"] is not None:
        routes.append(enclosure["svd_residual_upper"])
    if enclosure["selected_upper"] != min(routes):
        raise AssertionError("selected spectral upper bound is not the route intersection")

    value_iteration = read_json("value_iteration_exact.json")
    verify_artifact(value_iteration)
    check(value_iteration, "n_states", 100, 0.0)
    check(value_iteration, "certification_step", 41, 0.0)
    check(value_iteration, "audit_horizon", 180, 0.0)
    check(value_iteration, "post_certificate_policy_changes", 0, 0.0)
    replay = reproduce(
        build_gridworld(width=10, height=10, gamma=Fraction(9, 10)),
        audit_horizon=value_iteration["audit_horizon"],
    )
    archived_scientific = {
        key: value for key, value in value_iteration.items()
        if key != "elapsed_seconds_observational"
    }
    replayed_scientific = {
        key: value for key, value in replay.items()
        if key != "elapsed_seconds_observational"
    }
    if replayed_scientific != archived_scientific:
        raise AssertionError("exact-rational value-iteration replay differs from archive")

    app_b_text = require_fragments(
        "app_b.tex",
        (
            r"Picard test (enclosed $\bar q$) & $q_t^\ast>\bar q$ & 15.22 & 15 & 0 & 98.19\%",
            r"Damped-Picard relative & $10^{-5}$ & 50.51 & 50 & 0 & 98.19\%",
            r"Calibration zero-change relative & $0.0110191$ & 16.34 & 16 & 19 & 98.25\%",
            r"Calibration matched-mean relative & $0.0151341$ & 14.86 & 15 & 24 & 98.24\%",
            r"Prediction unchanged & 5 steps & 5.34 & 5 & 448 & 94.88\%",
            r"Absolute increment & $10^{-2}$ & 33.03 & 33 & 1 & 98.18\%",
            r"Absolute increment & $10^{-3}$ & 44.33 & 44 & 0 & 98.19\%",
            r"Absolute increment & $10^{-4}$ & 55.71 & 56 & 0 & 98.19\%",
            "acceptance index has median 15, 90th percentile 18, 99th percentile 27, and maximum 52",
            "ranges from 2.35 to 3.42; its mean, median, 90th-percentile, and 99th-percentile values are 2.76, 2.75, 2.93, and 3.12",
            "acceptance-index summary is median 5, 90th percentile 6, 99th percentile 9, and maximum 16",
            r"median normalised margin grows by $3.95\times$ and the median increment falls by $12.15\times$",
            r"$70.01\%$, $95.31\%$, and $100\%$ of examples satisfy $q_t^\ast>\bar q$",
            r"$3.180722943569$ and $0.902921159332$",
            r"$3.4804\times10^{-12}$ above an independent 70-decimal-digit calculation",
        ),
    )
    # The cost accounting is in the Supplementary Materials.
    require_fragments(
        "supp_cost.tex",
        (
            "Online times are median wall-clock seconds per complete 10,000-image test-set workload",
            r"$0.24627$ seconds, giving the $2.55\times$ and $4.56\times$ fixed-budget ratios",
            r"median $0.14731$ seconds (interquartile range $0.14705$--$0.14791$)",
            r"Against the 300-step fixed budget, setup breaks even after $0.985$ complete test-set workloads, or approximately 9848 images",
            r"$0.000136$ seconds",
        ),
    )
    # The article identifies the checkpoint by file name and
    # upstream commit; the SHA-256 digests are kept in SUPPLEMENT_MANIFEST.md.
    body_repro_text = require_fragments(
        "body_repro.tex",
        (
            r"\texttt{mnist\_fc\_model\_trained.pt}",
            r"(commit \texttt{6c224c4})",
            "MNIST is loaded in its standard 10,000-image test order",
            "the complete MDP record",
            "No new dataset was collected",
        ),
    )
    if re.findall(r"[0-9a-f]{64}", re.sub(r"[{}\s]+", "", body_repro_text)):
        raise AssertionError("body_repro.tex still prints a SHA-256 digest")
    manifest_text = re.sub(r"\s+", " ", (HERE / "SUPPLEMENT_MANIFEST.md").read_text())
    for label, digest in (
        ("checkpoint", run["checkpoint_sha256"]),
        ("MDP record", value_iteration["mdp_sha256"]),
    ):
        if digest not in manifest_text:
            raise AssertionError(f"SUPPLEMENT_MANIFEST.md lacks the {label} SHA-256 digest")

    manuscript_text = "\n".join(
        audited_source(name)
        for name in (
            "body_intro.tex",
            "body_mondeq.tex",
            "body_instances.tex",
            "body_value_iteration.tex",
            "body_repro.tex",
            "app_b.tex",
            "app_mondeq_methods.tex",
            "app_spectral.tex",
            "app_constants.tex",
            # The timing ratios are in the Supplementary Materials.
            "supp_cost.tex",
        )
    )
    if "0.902921159331" in manuscript_text:
        raise AssertionError("manuscript contains downward-truncated q upper bound")
    picard_test_vs_absolute = (
        run["online_in_memory_solver_timing_seconds"]["absolute_0.0001"]["median"]
        / run["online_in_memory_solver_timing_seconds"]["operator_enclosed_picard_test"]["median"]
    )
    if canonical_timing_environment and not math.isclose(
        picard_test_vs_absolute, 1.30, rel_tol=0.03
    ):
        raise AssertionError("Picard test versus absolute-1e-4 speedup drift")
    for token in (
        "0.902921159332",
        "15.22",
        "5.10",
        "2.55",
        "1.34",
        "1.65",
        "iteration 41",
    ):
        if token not in manuscript_text:
            raise AssertionError(f"manuscript token missing: {token}")
    if r"\ref{fig:information-ball}" not in (HERE / "body_orbit_geometry.tex").read_text(
        encoding="utf-8"
    ):
        raise AssertionError("The norm-only geometry figure is not cited in the English baseline section")
    legacy_tokens = (
        "certificate_delta", "certificate_no_delta", "validation_zero_flip_relative",
        "end_to_end_dynamic_timing_seconds", "\\delta=10^{-9}",
    )
    source_text = manuscript_text + (HERE / "reproduce_mondeq_mnist.py").read_text(encoding="utf-8")
    for token in legacy_tokens:
        if token in source_text:
            raise AssertionError(f"legacy monDEQ interface remains: {token}")
    visible_mondeq_text = "\n".join(
        audited_source(name)
        for name in (
            "body_abstract.tex",
            "body_intro.tex",
            "body_instances.tex",
            "body_mondeq.tex",
            "body_concl.tex",
            "zh_body_abstract.tex",
            "zh_body_intro.tex",
            "zh_body_instances.tex",
            "zh_body_mondeq.tex",
            "zh_body_concl.tex",
        )
        # The released supplement ships the English sources only, so the
        # Chinese mirror is absent there. Skip what is not present rather
        # than failing the audit a referee is told to run.
        if include_source(name) and (HERE / name).is_file()
    )
    forbidden_visible_terms = (
        "Picard--margin certificate",
        "Picard--margin certificates",
        "Picard–margin certificate",
        "Picard–margin certificates",
    )
    for token in forbidden_visible_terms:
        if token in visible_mondeq_text:
            raise AssertionError(f"ambiguous monDEQ claim terminology remains: {token}")

    theory_text = "\n".join(
        audited_source(name)
        for name in (
            "body_intro.tex",
            "body_certificate.tex",
            "zh_body_intro.tex",
            "zh_body_certificate.tex",
        )
        if include_source(name)
    )
    normalised_theory = re.sub(r"\s+", " ", theory_text)
    forbidden_quantifier_text = (
        "necessary and sufficient for every compatible map",
        "对每个相容映射都既充分又必要",
        "Every map in the construction keeps $v$ fixed",
        "构造中的每个映射都保持 $v$",
    )
    for token in forbidden_quantifier_text:
        if token in normalised_theory:
            raise AssertionError(f"incorrect pointwise threshold wording remains: {token}")
    for token in (
        "All compatible instances $(F,u,v)\\in\\mathfrak C(\\mathcal I)$",
        "They all retain these winners throughout their orbit closures",
        "constant-decoder convention",
    ) + (() if args.english_only else ("常值解码器的约定",)):
        if token not in normalised_theory:
            raise AssertionError(f"required threshold qualification missing: {token}")

    normalised_mondeq = re.sub(r"\s+", " ", visible_mondeq_text)
    for token in (
        "the theorem supplies the infinite-tail guarantee",
        "Every verified output",
        "This test certifies the fixed-point decision",
        "定理提供无限尾保证",
        "所有获验证输出",
        "该测试认证候选对应的不动点决策",
    ):
        if token in normalised_mondeq:
            raise AssertionError(f"overstated monDEQ guarantee remains: {token}")
    for token in (
        "the floating-point trajectory is not certified",
        "The fixed-point decision and the unobserved PR path remain uncertified",
    ) + (() if args.english_only else (
        "不动点决策与未观测的 PR 路径仍未认证",
        "而实际执行轨迹并未认证",
    )):
        if token not in normalised_mondeq:
            raise AssertionError(f"required monDEQ scope qualification missing: {token}")

    # The second- and third-step thresholds exchange roles beside alignment.
    # The theorem proves only that the third-step constraint is inactive for
    # c <= 199/200; the exchange itself is located numerically, and every
    # place the manuscript quotes it says so.
    crossing = read_json("phase_boundary.json")["aligned_crossing"]
    check(crossing, "one_minus_c", 2.203e-6, 1e-3)
    check(crossing, "degrees", 0.1203, 1e-3)
    check(crossing, "proved_inactive_below_degrees", 5.732, 1e-3)
    if crossing["degrees"] >= 0.13:
        raise AssertionError("manuscript states the exchange is below 0.13 degrees")
    # The scope map may only report ranges the theorems state. Its endpoints
    # are re-derived here from the exact curve data the figure script wrote.
    with (HERE / "artifacts/proved_regions.csv").open(encoding="utf-8") as handle:
        region_rows = list(csv.DictReader(handle))
    if Fraction(region_rows[0]["q_exact"]) != Fraction(1, 2):
        raise AssertionError("scope map does not start at the proved corner q = 1/2")
    if abs(float(region_rows[0]["angle_degrees"]) - 35.431) > 5e-4:
        raise AssertionError("scope map does not start at 35.431 degrees")
    if not all(Fraction(row["q_exact"]) <= Fraction(1067, 1250) for row in region_rows):
        raise AssertionError("scope map leaves the proved factor range")
    if max(float(row["q"]) for row in region_rows) >= (2 + math.sqrt(2)) / 4:
        raise AssertionError("scope map exceeds the curve's supremum")
    # The range table and the region figure are in body_directional_ranges.tex,
    # at the end of the section; their caption wording is audited here.
    require_fragments("body_directional_ranges.tex", (
        "Solid\nlines are exact thresholds",
        "Shaded areas are proved ranges that\nare not claimed to be maximal",
        "Unmarked parameters lie outside these\ntheorems",
    ))
    require_fragments("body_curve.tex", (
        "solving the two",
        "thresholds numerically puts the exchange at",
        "phase\\_boundary.py",
    ))
    # The introduction defers the numerical crossover to the threshold
    # section; the two remaining accounts must retain its numerical status.
    require_fragments("body_limits.tex", (
        "is active in a band numerically located at",
    ))

    extremal = read_json("rotation_extremality.json")
    counter = extremal["counterexample"]
    check(counter, "q", 0.55)
    check(counter, "c", 0.7)
    check(counter, "k", 5)
    check(counter, "rotation_value", 0.4878, 1e-3)
    check(counter, "attained", 0.5128, 1e-3)
    check(counter, "excess_percent", 5.1, 1e-2)
    check(counter, "affine_rank", 5)
    # Preserve the historical floating-point summary as a diagnostic only.
    # The manuscript relies on a separately supplied exact rational trace.
    if not counter["feasible_at_q"] or counter["worst_constraint"] < 0.0:
        raise AssertionError("the counterexample configuration is not feasible")
    for row in extremal["agreements"]:
        if abs(row["excess_percent"]) > 1e-3:
            raise AssertionError(
                f"rotation exceeded at q={row['q']}, k={row['k']}")
    # The rotation-failure subsection follows the rigidity theorem it bounds.
    # With its supplement it carries two witnesses: the planar reflection of
    # Example 1 and the seven-dimensional five-step trace. The fragments below
    # hold every printed number of both against the two verifiers that
    # recompute them.
    require_fragments("body_rotation_failure.tex", (
        'A Planar Reflection Exceeds the Rotation Support',
        'reflection of the plane exceeds every scaled rotation at the third step',
        '$a=(9/10,\\sqrt{19}/10)\\in\\R^2$',
        '$q+q^3-cq^2=8/25$',
        '$b_3(2/5,9/10)<3/10$',
        'by at least $1/50$',
        'while $\\det R=-1$ makes these increments',
        'The effect is purely angular',
        'by $(q+\\cdots+q^k)d$ for every compatible map',
        'at $c=1$ the reflection must send $\\xi$ to $-\\xi$',
        'longitudinal and transverse components compete',
        'the need for a factor restriction',
        'exact lower boundary of its validity remains open',
        'reflection_counterexample.py',
        'strictly above $0.51279$',
        'strictly below $0.487822$',
        'by more than $0.024968$',
        'certify_rotation_counterexample.py',
        'Both examples compare compatible maps with planar scaled rotations',
        'Determining the full nonlinear or affine optimum, and the smallest dimension needed to attain it, requires a separate optimization',
    ))
    require_fragments("body_limits.tex", (
        r"Section~\ref{sec:rotation-failure}",
    ))
    from certify_rotation_counterexample import verify as verify_counterexample
    verified_counter=verify_counterexample()
    if verified_counter != read_json("rotation_counterexample_verification.json"):
        raise AssertionError("the exact witness verification report is stale")

    # The reflection's three printed numbers are recomputed, not quoted: the
    # displacement by iterating the map, the comparison value by an exact root
    # count, and the separation as the difference of the two.
    from reflection_counterexample import verify as verify_reflection
    verified_reflection=verify_reflection()
    if verified_reflection != read_json("reflection_counterexample_verification.json"):
        raise AssertionError("the reflection verification report is stale")
    if (verified_reflection["displacement"], verified_reflection["rotation_upper"],
            verified_reflection["separation"]) != ("8/25", "3/10", "1/50"):
        raise AssertionError("the reflection numerals drifted from the manuscript")
    if verified_reflection["needs_interpolation"]:
        raise AssertionError("the reflection witness is claimed interpolation-free")
    if Fraction(verified_reflection["q"]) >= Fraction(4, 5):
        raise AssertionError(
            "the reflection no longer sits below the proved third-step factor range")

    # Corollary 1 turns the same positive definite remainder into a distance
    # bound, so the body must keep the constant, its rate and its degeneracy
    # together with the theorem they qualify.
    require_fragments("body_angular_finite.tex", (
        'The positive definite remainder also controls near-extremal traces',
        '\\kappa_2=\\bigl(3+2t-\\sqrt{(2t-1)^2+4}\\bigr)/(4W_2)',
        'd\\sqrt{\\varepsilon/\\kappa_j}',
        'square-root rate',
        '$\\kappa_2$ vanishes at $t=-1/4$, which is $c=1$',
        'No constant is therefore uniform over all angles',
    ))
    require_fragments("app_angular.tex", (
        "Proof of Corollary~\\ref{cor:near-extremal}",
        "the second\nfraction is nonnegative and may be dropped",
        "no attempt is made here to make them sharp",
    ))

    margins = read_json("free_family_margin.json")
    for horizon, row in margins["per_horizon"].items():
        if row["worst_free_margin"] < -1e-3:
            raise AssertionError(f"numerical free-family margin drift at k={horizon}")
        if row["worst_free_margin"] <= row["worst_sparse_margin"]:
            raise AssertionError(f"free family no better than sparse at k={horizon}")
    deep = margins["deep_scan"]
    if deep["cosine"] != 0.09:
        raise AssertionError("the deep scan is not at the measured angle")
    for horizon, row in deep["per_horizon"].items():
        if not row["strict"]:
            raise AssertionError(f"no positive numerical margin at k={horizon}")
    if set(deep["per_horizon"]) != {"8","16","24","32"}:
        raise AssertionError("the reported tested horizons have changed")
    require_fragments("app_angular.tex", (
        "numerical feasibility search",
        r"$k\in\{8,16,24,32\}$",
        "do not identify the sparse choice as the only obstruction",
    ))
    require_fragments("body_limits.tex", (
        '$k\\in\\{8,16,24,32\\}$',
        'Both searches use floating-point arithmetic',
        'A proof covering an interval of factors, every direction or every horizon remains open',
    ))

    derivation = read_json("angular_certificates.json")
    for horizon in ("2", "3"):
        row = derivation["checks"][horizon]
        if not row["parameterization_matches"]:
            raise AssertionError(f"angular parameterization drift at k={horizon}")
        if not row["reproduces_appendix"]:
            raise AssertionError(f"certificate multiplier drift at k={horizon}")
    for horizon in ("2", "3", "4"):
        lemma = derivation["checks"][horizon]["lemma"]
        if lemma["rank"] != lemma["expected_rank"]:
            raise AssertionError(f"multiplier rank drift at k={horizon}")
        if lemma["kept_rank"] != lemma["kept_columns"]:
            raise AssertionError(f"anchor/adjacent dependence at k={horizon}")
        if lemma["tangent_annihilates"] > 1e-12:
            raise AssertionError(f"tangent does not annihilate at k={horizon}")
    depth = derivation["sparsity_depth"]["smallest_multiplier"]
    for horizon in ("4", "6", "8"):
        if depth[horizon] <= 0:
            raise AssertionError(f"sparse multipliers turn negative by k={horizon}")
    if depth["10"] >= 0:
        raise AssertionError("the sparse choice no longer fails at the tenth step")
    # The construction that generates the certificates is stated, with its
    # located failure point, in the appendix, in the body and once in the
    # introduction. The checks above already verify it from
    # angular_certificates.json, so these fragments only keep the three
    # statements from drifting apart.
    require_fragments('app_angular.tex', (
        'Generating the Certificates, and Where the Construction Stops',
        'directly, together with their signs and definiteness',
        'It does not use the construction below or Lemma~\\ref{lem:multipliers}',
        'The multipliers solve the condition that the certificate identity has no linear part at the rotation trace',
        'the surplus one being the redundancy',
        'nonnegative through the eighth step',
        'the remainder matrix is tridiagonal',
        'The construction is therefore reusable at any step $k$ with',
    ))
    require_fragments('body_angular_finite.tex', (
        'nonnegative multiples of the slack in the pairwise Lipschitz inequalities',
        'The multipliers cancel all terms linear in the deviations',
        'for $c<1$ it is positive definite',
        'The proof of the theorem does not depend on Lemma~\\ref{lem:multipliers} or its nondegeneracy condition',
    ))
    # The certificate mechanism is audited in the theorem section and appendix
    # above; the introduction focuses on the three geometric conclusions.


    # Neither application meets the hypotheses of the all-future laws, so the
    # demonstration runs them on constructed instances inside eq:angular-region. Every printed
    # number below is read from the record the script writes, and the record's
    # own soundness and falsification criteria are asserted here too, so a
    # demonstration that lost its content could not keep passing.
    demo = read_json("directional_stopping_demo.json")
    check(demo, "q", 0.83)
    if abs(demo["classical_radius"] - 0.83 / 0.17) > 1e-12:
        raise AssertionError("the classical radius is not the Picard constant")
    wanted = {
        0.99980: (0.8300, 1, 5.88),
        0.99778: (0.8401, 2, 5.81),
        0.99501: (0.8565, 3, 5.70),
    }
    seen = {}
    for row in demo["runs"]:
        if row["cosine_at_fire"] < 199 / 200:
            raise AssertionError("a demonstration run leaves eq:angular-region")
        if row["lipschitz"] > 0.83 + 1e-9:
            raise AssertionError("a demonstration instance exceeds the factor")
        if row["min_tail_margin"] <= 0.0 or row["tail_steps_checked"] != 200:
            raise AssertionError("the certified decision flipped after acceptance")
        if row["directional_step"] > row["classical_step"]:
            raise AssertionError("the directional test fired later than classical")
        seen.setdefault(round(row["target_cosine"], 5), []).append(row)
    if set(seen) != set(wanted):
        raise AssertionError(f"demonstration directions changed: {sorted(seen)}")
    for cosine, (sigma, worst, ratio) in wanted.items():
        rows = seen[cosine]
        if any(abs(row["sigma"] - sigma) > 5e-5 for row in rows):
            raise AssertionError(f"printed Sigma drifted at c={cosine}")
        if any(row["worst_step_in_sigma"] != worst for row in rows):
            raise AssertionError(f"printed worst step drifted at c={cosine}")
        if any(abs(row["radius_ratio"] - ratio) > 5e-3 for row in rows):
            raise AssertionError(f"printed radius ratio drifted at c={cosine}")
        if {row["classical_step"] for row in rows if row["kind"] != "nonlinear"} != {12}:
            raise AssertionError(f"printed classical step drifted at c={cosine}")
        if {row["directional_step"] for row in rows if row["kind"] != "nonlinear"} != {9}:
            raise AssertionError(f"printed directional step drifted at c={cosine}")
        if any(row["classical_step"] - row["directional_step"] != 3
               for row in rows if row["kind"] == "nonlinear"):
            raise AssertionError("the nonlinear family no longer saves three steps")
    if {row["worst_step_in_sigma"] for row in demo["runs"]} != {1, 2, 3}:
        raise AssertionError("the demonstration stopped exercising all branches")
    bad = demo["falsification"]
    for key, value in (("sigma", 0.838817), ("shrunk_radius", 0.796876),
                       ("attained_by_compatible_rotation", 0.838817),
                       ("violation", 0.041941)):
        if abs(bad[key] - value) > 5e-6:
            raise AssertionError(f"the falsification numeral {key} drifted")
    if bad["attained_by_compatible_rotation"] <= bad["shrunk_radius"]:
        raise AssertionError("a radius below Sigma is no longer shown unsound")
    require_fragments("body_stopping_demo.tex", (
        'constructed instances within their factor and angle ranges',
        'The maps satisfy the contraction bound by construction',
        'coordinatewise $\\tanh$ cannot increase Euclidean distances',
        '$0.95\\Sigma=0.796876$ would be unsound',
        'reaches $0.838817$, exceeding',
        'by $0.041941$',
        'The radius ratio is near six, while the measured saving is three iterations',
        '$\\log\\frac{2}{2-q}/\\log(1/q)$',
        'runtime savings require a separate evaluation',
    ))
    require_fragments("body_lead_inst.tex", (
        'the new directional tests on constructed instances within their proved ranges',
        'Section~\\ref{sec:stopping-demo}',
        'The two application studies then measure the behavior and cost of classical stopping rules',
        'Both tests target agreement with the fixed-point output',
    ))

    gap = read_json("all_future_gap.json")
    check(gap, "qbar", 0.902921159332)
    check(gap, "norm_only_radius_factor", 9.30, 1e-3)
    check(gap, "per_angle|0.09|rotation_supremum", 4.81, 3e-3)
    check(gap, "per_angle|0.09|best_possible_gain", 1.93, 3e-3)
    check(gap, "per_angle|0.09|tail_crossing_depth", 30)
    check(gap, "per_angle|0.0|best_possible_gain", 1.80, 3e-3)
    check(gap, "per_angle|0.2|best_possible_gain", 2.11, 3e-3)
    for angle, rows in gap["extremal_check"].items():
        for horizon, row in rows.items():
            if abs(row["feasible_search"] - row["rotation"]) > 4e-10:
                raise AssertionError(
                    f"extremality check drifted at c={angle}, k={horizon}")
    require_fragments("body_limits.tex", (
        'agreeing to within $4\\times10^{-10}$',
        'Numerical evidence for rotation extremality',
        'A proof covering an interval of factors, every direction or every horizon remains open',
        'The unresolved proof step is to control enough finite horizons',
    ))

    # The Discussion reports the best possible directional gain as a
    # ceiling rather than a conditional improvement, and puts it next to the
    # measured conservatism of the norm-only radius. Both numbers are already
    # audited above and in the appendix; this guard keeps them in one paragraph
    # so the comparison cannot lose either half.
    ledger = require_fragments("body_limits.tex", (
        'computed ceiling is approximately $1.93$',
        'exceeds the largest subsequent motion of the same trajectory by a median factor of $2.75$',
        'ranging from $2.35$ to $3.42$',
        'Their different denominators prevent a decomposition of the measured slack using these two ratios',
    ))
    window = re.sub(r"\s+", " ", ledger)
    start = window.index("computed ceiling is approximately $1.93$")
    if "median factor of $2.75$" not in window[start:start + 1400]:
        raise AssertionError(
            "body_limits.tex: the 1.93 ceiling and the 2.75 measured "
            "conservatism must stay in the same passage")

    # The open-questions paragraph cites the observed contraction of
    # the recorded trajectories. Recomputed here from the frozen traces so the
    # two printed ratios cannot drift from the archive.
    increments = traces["d"][:, :51]
    ratios = increments[:, 1:] / increments[:, :-1]
    if not np.isfinite(ratios).all():
        raise AssertionError("step-ratio recomputation hit a zero increment")
    largest_ratio = float(ratios.max())
    largest_median = float(np.median(ratios, axis=1).max())
    if not 0.8501 <= largest_ratio < 0.8502 + 5e-5:
        raise AssertionError(f"largest observed step ratio drifted: {largest_ratio!r}")
    if not 0.8405 <= largest_median < 0.8406 + 5e-5:
        raise AssertionError(f"largest per-image median ratio drifted: {largest_median!r}")
    q_dagger = 0.85316953
    if not (largest_ratio < q_dagger and largest_median < q_dagger < 0.902921159332):
        raise AssertionError("the observed ratios no longer straddle q_dagger as reported")
    require_fragments("body_limits.tex", (
        'the ratio of consecutive',
        'increments never exceeds $0.8502$, and every image has a median ratio below',
        '$0.8406$',
        'A global factor of $0.903$ is consistent with contraction at $0.85$ along one orbit',
        'without supplying a replacement for $\\bar q$',
    ))

    # Ceiling map: the Discussion extends the single-point 1.93
    # ceiling to the whole (q, c) plane. Every printed number is re-read from
    # the frozen record and the bracket end is recomputed from the module, so
    # the prose cannot drift from directional_ceiling.py. The grid extrema and monotonicity are numerical observations.
    # Each b_k is attained, so their supremum bounds the true support below;
    # attainment of that supremum is not needed for the ceiling argument.
    import directional_ceiling as dc
    ceiling_map = read_json("directional_ceiling.json")
    check(ceiling_map, "qbar", 0.902921159332)
    check(ceiling_map, "network|0.090|ceiling", 1.93, 3e-3)
    check(ceiling_map, "network|0.000|ceiling", 1.80, 3e-3)
    check(ceiling_map, "network|0.090|worst_rotation_horizon", 23)
    check(ceiling_map, "aligned_edge|max_abs_support_minus_q_for_q_le_0.85", 0.0, 1e-9)
    if ceiling_map["aligned_edge"]["worst_rotation_horizons"] != [1]:
        raise AssertionError("aligned edge below q_dagger no longer peaks at the first step")
    near = ceiling_map["near_orthogonal"]["max_ceiling_for_c_le_0.1_and_q_le_0.95"]
    if not 2.0 < near <= 2.01:
        raise AssertionError(f"near-orthogonal ceiling maximum drifted: {near!r}")
    if not ceiling_map["near_orthogonal"]["orthogonal_column_monotone"]:
        raise AssertionError("the c = 0 ceiling column is no longer monotone in q")
    check(ceiling_map, "q_to_one_limit|0.00", 1.90, 5e-3)
    horizons = ceiling_map["network_worst_rotation_horizon_by_c"]
    if horizons["1.0"] != 5 or horizons["0.0"] != 25:
        raise AssertionError(f"worst rotation horizons at the network factor drifted: {horizons!r}")
    grid = ceiling_map["grid"]
    q_keys = [f"{q:.2f}" for q in ceiling_map["grid_q"]]
    c_keys = [f"{c:.2f}" for c in ceiling_map["grid_c"]]
    if len(q_keys) != 97 or len(c_keys) != 101:
        raise AssertionError("ceiling grid is not the 97 x 101 grid the caption states")
    for q in q_keys:
        if grid[q]["0.00"]["worst_rotation_horizon"] < 2:
            raise AssertionError(f"at c = 0 the first step became worst at q = {q}")
        row = [grid[q][c]["ceiling"] for c in c_keys]
        if any(b < a - 1e-9 for a, b in zip(row, row[1:])):
            raise AssertionError(f"ceiling is not monotone in c at q = {q}")
    for c in c_keys:
        column = [grid[q][c]["ceiling"] for q in q_keys]
        if any(b < a - 1e-9 for a, b in zip(column, column[1:])):
            raise AssertionError(f"ceiling is not monotone in q at c = {c}")
    bracket_end = dc.ceiling(dc.QBAR, 0.6031)[0]
    if abs(bracket_end - 3.20) > 5e-3:
        raise AssertionError(f"ceiling at the largest recorded cosine drifted: {bracket_end!r}")
    require_fragments("body_limits.tex", (
        'so the ceiling equals $1/(1-q)$',
        'On the sampled grid with $c\\le0.1$ and $q\\le0.95$, the computed ceiling stays below $2.01$',
        'a numerical exploration of the rescaled limit gives approximately $1.90$ as $q\\to1$',
        'a uniform bound and monotonicity over the continuous parameter region remain unproved',
        'the computed ceiling decreases from $3.20$ to $1.80$',
        'In this study, the normals therefore occupy directions with smaller possible improvements than on the aligned edge',
        'from the fifth step when aligned to the',
        'twenty-fifth when orthogonal, and it is the twenty-third at $c=0.09$',
        '$c=0$ the second step exceeds the first at every factor',
        'These peak times describe the rotation family',
        'through this lower bound on the true support',
        '$97\\times101$ cells',
        'Bounds between grid points and interval enclosures of the floating-point evaluations remain to be established',
        'remains an upper bound for the two-transition',
        'is not settled here',
    ))
    require_fragments('body_decision_consequence.tex', (
        'Computational cost and runtime are not evaluated, so computational benefits remain prospective',
        'to which the Euclidean results do not apply',
        'Equality cannot guarantee strict positivity because a compatible map attains the support',
    ))
    # The main claim surfaces contain the three core groups. Numerical ceiling
    # and application evidence is audited at its full S1 location above.
    require_fragments('body_abstract.tex', (
        'At the second future step, nonlinear maps exceed the affine optimum',
        'whereas planar maps exceed the scalar optimum',
        'attaining the support forces the rotation trace',
        'the exact all-future support is the largest of the first three supports',
        'we evaluated the window criterion for keeping the current class unchanged over the next three iterates',
        'The general all-future problem remains open beyond the proved ranges',
    ))
    require_fragments('body_intro.tex', (
        'We answer three questions for $n\\ge2$',
        'How far can the second iterate move opposite the observed step?',
        'What are the convex hulls of $\\mathcal R_2$ and $\\mathcal R_3$?',
        'Can a later iterate exceed the sharp first-step bound?',
        'exclude every remaining iterate',
    ))
    for name in ('body_abstract.tex', 'body_intro.tex', 'body_concl.tex'):
        front = (HERE / name).read_text()
        for secondary_number in ('2.01', '15.22', '11.84', '5.88'):
            if secondary_number in front:
                raise AssertionError(f"{name}: secondary numerical result restored to core narrative")
    require_fragments("body_limits.tex", (
        'an attained rotation value gives a lower bound on that support',
        'It therefore limits every all-future directional law compatible with the same observation model',
    ))

    # The introduction says how far the chained estimate is from the sharp
    # value. Both numbers are recomputed here in exact arithmetic from the
    # theorem's own piecewise formula, so the comparison cannot drift.
    q_half = Fraction(1, 2)
    chained = q_half + q_half ** 2
    sharp_low = q_half * (1 + q_half) / (1 + 2 * q_half)
    sharp_high = q_half ** 2 + Fraction(1, 8)
    if sharp_low != sharp_high:
        raise AssertionError("the two beta_2 branches disagree at q = 1/2")
    if chained != Fraction(3, 4) or sharp_low != Fraction(3, 8):
        raise AssertionError(
            f"chained/sharp comparison drifted: {chained} against {sharp_low}")
    if chained != 2 * sharp_low:
        raise AssertionError("the chained estimate is no longer twice the sharp value")
    require_fragments('body_intro.tex', (
        'overstates the backward displacement by up to a factor of two',
        'The factor is attained at $q=1/2$, where chaining allows $q+q^2=3/4$',
        'whereas the true maximum is $3/8$',
    ))

    endpoint = read_json("mondeq_full_pair_endpoint.json")
    check(endpoint, "images", 10000)
    check(endpoint, "qbar", 0.902921159332)
    check(endpoint, "norm_only|mean_index", 15.22, 5e-4)
    check(endpoint, "full_pair|mean_index", 11.84, 5e-4)
    check(endpoint, "paired_mean_saving_steps", 3.38, 2e-3)
    check(endpoint, "paired_pass_ratio", 1.285, 1e-3)
    check(endpoint, "binding_cosine_mean", 0.094, 1e-2)
    check(endpoint, "realised_radius_ratio_mean", 0.481, 2e-3)
    check(endpoint, "norm_only|disagreeing_with_limit", 0)
    check(endpoint, "full_pair|disagreeing_with_limit", 0)
    if not endpoint["full_pair_never_later"]:
        raise AssertionError("full-pair rule accepted later than the ball somewhere")
    timing = endpoint["online_timing_seconds"]
    check(timing, "norm_only|median", 0.08397, 0.06)
    check(timing, "full_pair|median", 0.11196, 0.06)
    check(timing, "paired_speedup_full_pair_over_norm_only", 0.750, 0.04)
    if timing["paired_speedup_full_pair_over_norm_only"] >= 1.0:
        raise AssertionError("manuscript states the full-pair rule is slower in wall clock")
    require_fragments("body_instances.tex", (
        "mean index of $11.84$ against $15.22$",
        "$1.285$-fold reduction in forward passes",
        "Caching removes the extra decoder matrix product",
        "essentially equal runtime, not a speedup",
        "This comparison concerns only the endpoint",
    ))

    cached=read_json("mondeq_cached_endpoint.json")
    check(cached,"protocol|images",10000)
    check(cached,"protocol|horizon",300)
    check(cached,"qbar",0.902921159332)
    check(cached,"trace|all_step_decision_differences",0)
    check(cached,"trace|acceptance_index_differences",0)
    for policy,mean in (("norm_only",15.2159),("full_pair_explicit",11.8407),
                        ("full_pair_cached",11.8407)):
        check(cached,f"trace|policies|{policy}|mean_index",mean)
        check(cached,f"trace|policies|{policy}|coverage",1)
        check(cached,f"trace|policies|{policy}|reference_differences",0)
    import statistics
    primary=cached["primary_timing"]
    for policy,row in primary.items():
        if len(row["raw"])!=10 or row["median"]!=statistics.median(r["total"] for r in row["raw"]):
            raise AssertionError(f"cached timing summary mismatch for {policy}")
        if policy!="norm_only":
            ratios=[a["total"]/b["total"] for a,b in zip(primary["norm_only"]["raw"],row["raw"])]
            if row["paired_speedup_over_norm_only"]!=statistics.median(ratios):
                raise AssertionError("cached paired ratios do not match the raw rounds")
    check(cached,"primary_timing|norm_only|median",0.09266,1e-4)
    check(cached,"primary_timing|full_pair_explicit|median",0.11389,1e-4)
    check(cached,"primary_timing|full_pair_cached|median",0.09257,1e-4)
    check(cached,"primary_timing|full_pair_cached|paired_speedup_over_norm_only",0.995,1e-4)
    require_fragments("body_instances.tex",(
        "$0.09266$ seconds (norm-only)",
        "$0.11389$ (explicit direction)",
        "$0.09257$ (cached logits)",
        "paired speedup of the cached rule over norm-only is $0.995$",
    ))

    angle = read_json("mondeq_decision_angle.json")
    check(angle, "images", 10000)
    check(angle, "iterations", 300)
    check(angle, "state_dimension", 87)
    check(angle, "most_aligned_degrees", 52.9, 1e-3)
    check(angle, "widest_corner_degrees", 35.4, 1e-3)
    check(angle, "per_lag|1|mean_abs_cosine", 0.118, 5e-3)
    check(angle, "random_direction_mean_abs_cosine", 0.086, 1e-2)
    check(angle, "max_cosine_over_lags", 0.6031, 5e-4)
    for lag, row in angle["per_lag"].items():
        if row["share_above_corner"] != 0.0:
            raise AssertionError(f"lag {lag} reaches the theorem's angular corner")
    require_fragments("body_limits.tex", (
        'The measured directions also fall outside the angular range',
        'the largest cosine',
        'is $0.6031$, an angle',
        '$52.9$ degrees',
        'cosine over competing classes is $0.118$, or $1.38$ times the $0.086$',
        'alignment here is only $1.38$ times the random reference',
    ))

    window = read_json("mondeq_window_certification.json")
    check(window, "images", 10000)
    check(window, "horizon", 300)
    check(window, "qbar", 0.902921159332)
    check(window, "trajectory_consistency|predictions_identical", True)
    check(window, "closed_form_check|samples", 20003)
    if not window["trajectory_consistency"]["max_absolute_increment_gap"] <= 8.4e-15:
        raise AssertionError("window replay drifted from the archived increments")
    if not window["closed_form_check"]["max_abs_difference_to_theta_grid"] <= 3.4e-10:
        raise AssertionError("closed-form supports drifted from the angle scan")
    printed = {
        "2": {"exact": 7.57, "classical": 8.12, "earlier": 5574, "only": 5584,
              "ratio": (1.05, 1.31, 1.14)},
        "3": {"exact": 8.54, "classical": 9.43, "earlier": 8926, "only": 8967,
              "ratio": (1.07, 1.49, 1.22)},
    }
    for h, row in printed.items():
        result = window["results"][h]
        check(result, "exact|first_step_mean", row["exact"], 1e-3)
        check(result, "classical|first_step_mean", row["classical"], 1e-3)
        check(result, "first_step_gain|images_earlier", row["earlier"])
        check(result, "first_step_gain|images_later", 0)
        check(result, "exact_only_states", row["only"])
        check(result, "classical_only_states", 0)
        check(result, "verdicts_changed_by_cached_score_cosine", 0)
        low, high, middle = row["ratio"]
        check(result, "classical_to_exact_radius_ratio_moving_pairs|min", low, 5e-3)
        check(result, "classical_to_exact_radius_ratio_moving_pairs|max", high, 5e-3)
        check(result, "classical_to_exact_radius_ratio_moving_pairs|median", middle, 5e-3)
        for kind in ("exact", "classical"):
            check(result, kind + "|soundness_violations", 0)
            check(result, kind + "|images_certified_at_least_once", 10000)
    check(window, "results|3|exact|first_step_median", 8.0)
    check(window, "results|3|classical|first_step_median", 9.0)
    check(window, "results|3|exact|soundness_checked_states", 2894618)
    check(window, "results|3|classical|soundness_checked_states", 2885651)
    check(window, "results|3|first_step_gain|mean_steps_saved", 0.9, 1e-2)
    check(window, "cosines|mean_abs", 0.12, 2e-2)
    check(window, "cosines|max", 0.598, 2e-3)
    check(window, "cosines|min", -0.577, 2e-3)
    bins = window["results"]["3"]["pairwise_by_cosine_bin"]
    band = next(b for b in bins if b["bin"] == [0.1, 0.5])
    check(band, "classical_certified_share", 0.883, 1e-3)
    check(band, "exact_certified_share", 0.902, 1e-3)
    require_fragments("body_decision_consequence.tex", (
        "three-step window at mean index $8.54$ (median $8$), against $9.43$",
        "It certified earlier on $8{,}926$ images and later on none",
        "The classical radius was $1.07$ to $1.49$ times the exact one",
        "(median $1.22$)",
        "(mean $|c|=0.12$)",
        "No certified window contained a change of the recorded decision",
        "runtime was not measured",
    ))
    require_fragments("body_concl.tex", (
        "first satisfied $0.9$ iterations earlier on average",
    ))
    require_fragments("body_instances.tex", (
        "within $8.4\\times10^{-15}$",
        "to within $3.4\\times10^{-10}$",
        "$8{,}967$ states that the comparator",
        "($5{,}584$ at $H=2$)",
        "$1.05$ to $1.31$ at $H=2$ (median $1.14$)",
        "from $88.3\\%$ to $90.2\\%$",
        "No decision changed in $2{,}894{,}618$ exact and $2{,}885{,}651$ classical",
        "$[-0.577,0.598]$",
        "$7.57$ & $7$ & $5$--$10$ & $5{,}574$",
        "$8.12$ & $8$ & $6$--$11$",
        "$8.54$ & $8$ & $6$--$11$ & $8{,}926$",
        "$9.43$ & $9$ & $7$--$12$",
    ))

    sweep = read_json("synthetic_qbar_sweep.json")
    check(sweep, "true_factor", 0.9)
    check(sweep, "selected|0.900|first_acceptance_state", 14)
    check(sweep, "selected|0.999|radius_over_exact_tail", 111.0, 1e-12)

    required = (
        "artifacts/mondeq_mnist10k_traces.npz",
        "artifacts/mondeq_alpha_grid.csv",
        "artifacts/reference_metadata_audit.json",
        "artifacts/mondeq_settle_10k.csv",
        "artifacts/mondeq_qstar_10k.csv",
        "artifacts/mondeq_spectral_high_precision.json",
        "artifacts/value_iteration_exact.json",
        "artifacts/mondeq_decision_angle.json",
        "measure_decision_angle.py",
        "artifacts/mondeq_full_pair_endpoint.json",
        "measure_full_pair_rule.py",
        "artifacts/all_future_gap.json",
        "measure_all_future_gap.py",
        "artifacts/angular_certificates.json",
        "angular_certificates.py",
        "artifacts/free_family_margin.json",
        "free_family_margin.py",
        "artifacts/rotation_extremality.json",
        "rotation_extremality.py",
        "artifacts/phase_boundary.json",
        "phase_boundary.py",
        "tail_lemmas.py",
        "test_phase_boundary.py",
        "body_curve.tex",
        "app_curve.tex",
        "body_limits.tex",
        "figs/fig_mondeq_certification.pdf",
        "figs/fig_information_ball.pdf",
        "figs/fig_mondeq_qstar.pdf",
        "figs/fig_synthetic_qbar_sweep.pdf",
        "reproduce_mondeq_mnist.py",
        "reproduce_value_iteration.py",
        "test_value_iteration.py",
        "test_certificate_math.py",
        "test_mondeq_trace_logic.py",
        "crosscheck_spectral_high_precision.py",
        "audit_references.py",
        "make_theory_figure.py",
        "make_directional_figure.py",
        "make_region_figure.py",
        "figs/fig_proved_regions.pdf",
        "artifacts/proved_regions.csv",
        "reflection_counterexample.py",
        "test_reflection_counterexample.py",
        "artifacts/reflection_counterexample_verification.json",
        "demonstrate_directional_stopping.py",
        "test_stopping_demo.py",
        "artifacts/directional_stopping_demo.json",
        "body_stopping_demo.tex",
        "directional_ceiling.py",
        "make_ceiling_figure.py",
        "test_directional_ceiling.py",
        "artifacts/directional_ceiling.json",
        "artifacts/directional_ceiling.csv",
        "figs/fig_directional_ceiling.pdf",
        "body_directional_guide.tex",
        "app_mondeq_methods.tex",
        "app_spectral.tex",
        "figs/fig_directional_geometry.pdf",
        "artifacts/directional_support_plot.csv",
        "run_supplement.py",
        "app_b.tex",
        "body_repro.tex",
    )
    missing = [name for name in required if not (HERE / name).is_file()]
    if missing:
        raise FileNotFoundError("missing Mathematics artifacts: " + ", ".join(missing))
    timing_note = (
        "canonical timing claims checked"
        if canonical_timing_environment
        else "foreign-hardware timing values treated as observational"
    )
    print(
        "Mathematics numerical audit passed "
        f"(claims, full traces, exact replay; {timing_note})."
    )


if __name__ == "__main__":
    main()
