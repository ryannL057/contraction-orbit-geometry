"""Compare fresh MNIST results with the publication and audit new timing evidence."""

import csv
import json
import math
import re
from decimal import Decimal, localcontext
from pathlib import Path

from release_files import ReleaseError, sha256

RTOL = 1e-10
ATOL = 1e-12
# These fields describe a particular execution, not a mathematical result. The hashes
# are taken over computed matrices, whose last bits depend on the processor and on the
# number of threads.
OBSERVATIONS = {
    "mondeq_mnist10k.json": {
        "checkpoint",
        "environment",
        "damped_operator_sha256",
        "pr_inverse_sha256",
        "alpha_selection.grid_csv",
        "alpha_selection.grid_csv_sha256",
        "trace_kernel_timing_seconds",
        "setup_timing_seconds",
        "optional_diagnostic_timing_seconds",
        "online_in_memory_solver_timing_seconds",
        "direct_paired_speedups",
        "setup_break_even",
        "total_reproduction_wall_seconds",
    },
    "mondeq_decision_angle.json": set(),
    "mondeq_window_certification.json": {
        "environment",
        "evaluation_seconds",
        "trajectory_consistency.max_absolute_increment_gap",
        "trajectory_consistency.max_relative_increment_gap_where_archived_d_at_least_1e-10",
        "closed_form_check.max_abs_difference_to_theta_grid",
    },
    "mondeq_full_pair_endpoint.json": {"online_timing_seconds"},
    "mondeq_cached_endpoint.json": {"environment", "primary_timing", "instrumented_timing"},
    "mondeq_spectral_high_precision.json": {
        "elapsed_seconds_observational",
        "damped_operator_sha256",
        "sigma_max",
        "rayleigh_lower",
        "outward_upper",
        "upper_minus_high_precision",
    },
    "mondeq_settle_10k.json": set(),
    "mondeq_qstar_10k.json": set(),
}
# Statistics over all image-class pairs whose last step is longer than 1e-13. Late steps are
# rounding noise of about that size, so the processor and the number of threads decide
# which of the 14 million pairs are counted. Six runs with other settings moved the counts
# by at most 306 and the averages and shares by at most 0.0004. The limits below are about
# three times as large. No other result moved by more than RTOL and ATOL allow.
NOISY_STATISTICS = {
    "mondeq_decision_angle.json": re.compile(r"per_lag\.\d\.(samples|mean_abs_cosine)"),
    "mondeq_window_certification.json": re.compile(
        r"cosines\.(pairs_with_d_above_floor|mean_abs|min)"
        r"|results\.\d\.classical_to_exact_radius_ratio_moving_pairs\.(pairs|median|min)"
        r"|results\.\d\.pairwise_by_cosine_bin\[\d\]\.(pairs|\w+_certified_share)"
    ),
}
NOISY_PAIRS = 1000
NOISY_VALUE = 1e-3


def _compare(expected, actual, label, excluded=(), path=""):
    if path in excluded:
        return
    location = f"{label}:{path}"
    noisy = NOISY_STATISTICS.get(label)
    if noisy and noisy.fullmatch(path):
        tolerance = NOISY_PAIRS if isinstance(expected, int) else NOISY_VALUE
        if type(actual) is not type(expected) or not abs(actual - expected) <= tolerance:
            raise ReleaseError(f"{location}: published={expected!r}, replayed={actual!r}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ReleaseError(f"{location}: fields differ")
        for key in expected:
            _compare(expected[key], actual[key], label, excluded, f"{path}.{key}".lstrip("."))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ReleaseError(f"{location}: list length differs")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _compare(left, right, label, excluded, f"{path}[{index}]")
    elif isinstance(expected, float):
        if (
            not isinstance(actual, (int, float))
            or isinstance(actual, bool)
            or not math.isfinite(actual)
            or not math.isclose(expected, actual, rel_tol=RTOL, abs_tol=ATOL)
        ):
            raise ReleaseError(f"{location}: published={expected!r}, replayed={actual!r}")
    elif type(expected) is not type(actual) or expected != actual:
        raise ReleaseError(f"{location}: published={expected!r}, replayed={actual!r}")


def compare_record(name, reference, actual):
    if name == "mondeq_full_pair_endpoint.json":
        # Known archive erratum: its "aligned" field contains the orthogonal
        # value. The original program already has both correct formulas. Keep
        # the frozen JSON intact and check each fresh value against its formula.
        q = reference["qbar"]
        reference = {
            **reference,
            "orthogonal_radius_ratio": 1.0 / (1.0 + q),
            "aligned_radius_ratio": (1.0 - q) / (1.0 + q),
        }
    _compare(reference, actual, name, OBSERVATIONS[name])
    if name == "mondeq_window_certification.json":
        # A smaller replay error is valid. Bound diagnostics rather than trying
        # to reproduce the original rounding error itself.
        bounds = [
            (actual["trajectory_consistency"], "max_absolute_increment_gap", ATOL),
            (
                actual["trajectory_consistency"],
                "max_relative_increment_gap_where_archived_d_at_least_1e-10",
                ATOL / 1e-10,
            ),
            (actual["closed_form_check"], "max_abs_difference_to_theta_grid", 3.4e-10),
        ]
        for record, key, upper in bounds:
            value = record[key]
            if not math.isfinite(value) or not 0 <= value <= upper:
                raise ReleaseError(f"{name}:{key}: diagnostic exceeds {upper}")
    elif name == "mondeq_spectral_high_precision.json":
        # These numbers are stored as text. The 70 digits of sigma_max are exact for
        # one rounding of the matrix, so they are compared as ordinary numbers too.
        for key in ["sigma_max", "rayleigh_lower", "outward_upper", "upper_minus_high_precision"]:
            _compare(float(reference[key]), float(actual[key]), f"{name}:{key}")
        with localcontext() as context:
            context.prec = 100
            lower, sigma, upper, gap = [
                Decimal(actual[key])
                for key in [
                    "rayleigh_lower",
                    "sigma_max",
                    "outward_upper",
                    "upper_minus_high_precision",
                ]
            ]
            if (
                not all(value.is_finite() for value in [lower, sigma, upper, gap])
                or not lower <= sigma <= upper
                or abs(gap - (upper - sigma)) > Decimal("1e-24")
            ):
                raise ReleaseError(f"{name}: invalid spectral bracket or gap")


def compare_traces(reference, actual) -> dict[str, float]:
    """Compare every trajectory array; return the largest absolute error in each."""
    import numpy as np

    errors = {}
    with np.load(reference, allow_pickle=False) as old, np.load(actual, allow_pickle=False) as new:
        if set(old.files) != set(new.files):
            raise ReleaseError("Trajectory array names differ")
        for name in old.files:
            left, right = old[name], new[name]
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ReleaseError(f"Trajectory {name}: shape or dtype differs")
            if np.issubdtype(left.dtype, np.floating):
                # the rule of math.isclose, as for the JSON records
                size = np.maximum(np.abs(left), np.abs(right))
                valid = np.isfinite(size).all() and np.all(
                    np.abs(left - right) <= np.maximum(RTOL * size, ATOL)
                )
            else:
                valid = np.array_equal(left, right)
            if not valid:
                raise ReleaseError(f"Trajectory {name}: values differ or are nonfinite")
            errors[name] = float(np.max(np.abs(left.astype(float) - right.astype(float))))
    return errors


def _close(actual, expected, label):
    import numpy as np

    left, right = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if (
        left.shape != right.shape
        or not np.isfinite(left).all()
        or not np.allclose(left, right, rtol=1e-12, atol=1e-15)
    ):
        raise ReleaseError(f"{label}: inconsistent timing statistic")


def _series(row, repeats, label):
    import numpy as np

    raw = np.asarray(row["raw"], dtype=float)
    if raw.shape != (repeats,) or not np.isfinite(raw).all() or not (raw > 0).all():
        raise ReleaseError(f"{label}.raw: require {repeats} finite positive rounds")
    for key, percentile in [("median", 0.5), ("p25", 0.25), ("p75", 0.75)]:
        _close(row[key], np.quantile(raw, percentile), f"{label}.{key}")
    return raw


def _same_keys(reference, actual, label):
    if reference.keys() != actual.keys():
        raise ReleaseError(f"{label}: missing or unexpected timing fields")


def _main_timings(reference, run):
    import numpy as np

    setup = run["setup_timing_seconds"]
    online = run["online_in_memory_solver_timing_seconds"]
    _same_keys(reference["setup_timing_seconds"], setup, "setup")
    _same_keys(reference["online_in_memory_solver_timing_seconds"], online, "online")
    setup_rounds = {
        key: _series(row, run["setup_timing_protocol"]["repeats"], f"setup.{key}")
        for key, row in setup.items()
    }
    components = sum(
        setup_rounds[key]
        for key in [
            "checkpoint_digest_and_warm_cache_load",
            "fp64_conversion_and_operator_assembly",
            "alpha_grid_outward_enclosure",
            "decoder_pairwise_lipschitz",
        ]
    )
    if np.any(setup_rounds["required_total"] + 1e-12 < components):
        raise ReleaseError("setup.required_total: shorter than its component sum")
    rounds = {
        key: _series(row, run["online_timing_protocol"]["repeats"], f"online.{key}")
        for key, row in online.items()
    }
    for key, row in online.items():
        paired = rounds["reference_300"] / rounds[key]
        _close(row["paired_speedup_raw"], paired, f"online.{key}.paired_raw")
        _close(row["speedup_vs_reference_300"], np.median(paired), f"online.{key}.paired_median")
    direct = run["direct_paired_speedups"]
    _same_keys(reference["direct_paired_speedups"], direct, "direct_paired")
    for key, baseline, tested in [
        (
            "picard_test_vs_damped_relative",
            "damped_picard_released_relative_1e-5",
            "operator_enclosed_picard_test",
        ),
        (
            "pr_verifier_vs_pr_relative",
            "pr_released_relative_1e-5",
            "pr_candidate_operator_enclosed_test",
        ),
    ]:
        paired = rounds[baseline] / rounds[tested]
        _close(direct[key]["raw"], paired, f"direct_paired.{key}.raw")
        _close(direct[key]["median"], np.median(paired), f"direct_paired.{key}.median")
    saved = online["reference_300"]["median"] - online["operator_enclosed_picard_test"]["median"]
    required = setup["required_total"]["median"]
    if saved == 0:
        raise ReleaseError(
            "setup_break_even: zero online saving makes the recorded ratio undefined"
        )
    for key, expected in {
        "setup_median_seconds": required,
        "online_savings_per_workload_seconds": saved,
        "images_per_workload": run["n"],
        "workloads": required / saved,
        "images": required / saved * run["n"],
    }.items():
        _close(run["setup_break_even"][key], expected, f"setup_break_even.{key}")


def _endpoint_timings(reference, run):
    import numpy as np

    timing = run["online_timing_seconds"]
    _compare(
        reference["online_timing_seconds"]["protocol"],
        timing["protocol"],
        "endpoint timing protocol",
    )
    _same_keys(reference["online_timing_seconds"], timing, "endpoint timing")
    repeats = timing["protocol"]["timing_repeats"]
    norm = _series(timing["norm_only"], repeats, "endpoint.norm_only")
    pair = _series(timing["full_pair"], repeats, "endpoint.full_pair")
    _close(timing["paired_speedup_raw"], norm / pair, "endpoint.paired_raw")
    _close(
        timing["paired_speedup_full_pair_over_norm_only"],
        np.median(norm / pair),
        "endpoint.paired_median",
    )


def _cached_timings(reference, run):
    import numpy as np

    for group in ["primary_timing", "instrumented_timing"]:
        timing = run[group]
        _same_keys(reference[group], timing, group)
        totals = {}
        for policy, row in timing.items():
            label = f"{group}.{policy}"
            if len(row["raw"]) != run["protocol"]["repeats"]:
                raise ReleaseError(f"{label}.raw: wrong number of timing rounds")
            columns = {key: [] for key in ["iteration", "readout", "check", "other", "total"]}
            for sample in row["raw"]:
                _same_keys(columns, sample, label)
                if (
                    any(not math.isfinite(value) or value < 0 for value in sample.values())
                    or sample["total"] <= 0
                ):
                    raise ReleaseError(f"{label}.raw: invalid timing component")
                _close(
                    sample["total"],
                    sum(sample[k] for k in columns if k != "total"),
                    f"{label}.total",
                )
                for key in columns:
                    columns[key].append(sample[key])
            totals[policy] = np.asarray(columns["total"])
            _close(row["median"], np.median(totals[policy]), f"{label}.median")
            if group == "instrumented_timing":
                _same_keys(columns, row["component_medians"], label)
                for key, values in columns.items():
                    _close(
                        row["component_medians"][key], np.median(values), f"{label}.{key}.median"
                    )
        for policy in timing:
            if policy != "norm_only":
                _close(
                    timing[policy]["paired_speedup_over_norm_only"],
                    np.median(totals["norm_only"] / totals[policy]),
                    f"{group}.{policy}.paired_median",
                )


def validate_timings(name, reference, actual):
    validators = {
        "mondeq_mnist10k.json": _main_timings,
        "mondeq_full_pair_endpoint.json": _endpoint_timings,
        "mondeq_cached_endpoint.json": _cached_timings,
    }
    try:
        if name in validators:
            validators[name](reference, actual)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ReleaseError(f"{name}: malformed timing evidence ({error})") from error


def _compare_csv(reference, actual):
    with reference.open(newline="") as first, actual.open(newline="") as second:
        old, new = list(csv.DictReader(first)), list(csv.DictReader(second))

    def values(rows):
        for row in rows:
            for key, value in row.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
        return rows

    _compare(values(old), values(new), reference.name)


def verify_results(reference_dir: Path, results_dir: Path):
    reference, records = {}, {}
    for name in OBSERVATIONS:
        reference[name] = json.loads((reference_dir / name).read_text())
        records[name] = json.loads((results_dir / name).read_text())
        compare_record(name, reference[name], records[name])
        validate_timings(name, reference[name], records[name])
    main = records["mondeq_mnist10k.json"]
    if sha256(results_dir / "mondeq_alpha_grid.csv") != main["alpha_selection"]["grid_csv_sha256"]:
        raise ReleaseError("New damping-grid file does not match the new run record")
    spectral = records["mondeq_spectral_high_precision.json"]
    if spectral["damped_operator_sha256"] != main["damped_operator_sha256"]:
        raise ReleaseError("The 70-digit check used a different matrix from the main study")
    for name in ["mondeq_alpha_grid.csv", "mondeq_settle_10k.csv", "mondeq_qstar_10k.csv"]:
        _compare_csv(reference_dir / name, results_dir / name)
    errors = compare_traces(
        reference_dir / "mondeq_mnist10k_traces.npz", results_dir / "mondeq_mnist10k_traces.npz"
    )
    for name in ["fig_mondeq_certification.pdf", "fig_mondeq_qstar.pdf"]:
        with (results_dir.parent / "figs" / name).open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ReleaseError(f"{name}: missing PDF output")
    seconds = {
        rule: {
            "published": row["median"],
            "new": main["online_in_memory_solver_timing_seconds"][rule]["median"],
        }
        for rule, row in reference["mondeq_mnist10k.json"][
            "online_in_memory_solver_timing_seconds"
        ].items()
    }
    archived = reference["mondeq_full_pair_endpoint.json"]["aligned_radius_ratio"]
    fresh = records["mondeq_full_pair_endpoint.json"]["aligned_radius_ratio"]
    return {
        "test_accuracy": main["accuracy_at_horizon"],
        "contraction_bound": main["q_upper"],
        "records_compared": list(OBSERVATIONS),
        "trajectories_identical": not any(errors.values()),
        "largest_trajectory_errors": errors,
        "median_seconds": seconds,
        "known_difference": {
            "field": "mondeq_full_pair_endpoint.json: aligned_radius_ratio",
            "published": archived,
            "new": fresh,
            "reason": "The published record stores the orthogonal ratio 1/(1+q) in this field. "
            "The program computes the aligned ratio (1-q)/(1+q).",
        },
    }
