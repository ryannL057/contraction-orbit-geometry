#!/usr/bin/env python3
"""When does a public network's prediction become safe for its next three iterates?

Runs the damped monDEQ iteration on the 10,000 MNIST test images. After every step, the
exact bound of Theorem 2 and the classical bound each try to certify that the predicted
class cannot change during the next three iterates. The script reports when each bound
first succeeds and compares this with the published record. It also checks the certified
windows of three iterates that the run completed and counts those in which the class changed.
"""

import argparse
import csv
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

from contraction_orbits import class_is_certified
from contraction_orbits.mondeq import (
    CHECKPOINT,
    LIPSCHITZ_BOUND,
    TEST_IMAGES,
    load_images,
    load_network,
)

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "supplement/artifacts/mondeq_window_certification.json"
STEPS = 3
BOUNDS = ("exact", "classical")


def follow(network, images, limit=300):
    """Iteration at which each bound first certifies each image, the number of windows
    certified by the exact bound that end within the run, and in how many the class changed."""
    first = {bound: np.zeros(len(images), dtype=int) for bound in BOUNDS}
    history = []  # per iteration: the predicted classes, and which the exact bound certifies
    iterates = network.iterates(images)
    u = next(iterates)
    for k, v in enumerate(islice(iterates, limit), 1):
        for bound in BOUNDS:
            certified = class_is_certified(
                u, v, network.weight, network.bias, LIPSCHITZ_BOUND, STEPS, bound
            )
            first[bound][(first[bound] == 0) & certified] = k
            if bound == "exact":
                history.append((network.classify(v), certified))
        u = v
        found = np.concatenate(list(first.values()))
        if found.all() and k == found.max() + STEPS:
            break
    else:
        raise RuntimeError(f"some images were not certified within {limit} iterations")

    windows = changed = 0
    for k, (now, certified) in enumerate(history[:-STEPS], 1):
        later = np.array([classes for classes, _ in history[k : k + STEPS]])
        windows += int(certified.sum())
        changed += int((certified & (later != now).any(axis=0)).sum())
    return first, windows, changed


def summarize(first) -> dict:
    gain = first["classical"] - first["exact"]
    return {
        "exact_mean": float(first["exact"].mean()),
        "exact_median": float(np.median(first["exact"])),
        "classical_mean": float(first["classical"].mean()),
        "classical_median": float(np.median(first["classical"])),
        "images_earlier": int((gain > 0).sum()),
        "images_later": int((gain < 0).sum()),
        "mean_steps_saved": float(gain.mean()),
    }


def published() -> dict:
    result = json.loads(RECORD.read_text())["results"][str(STEPS)]
    return {
        "exact_mean": result["exact"]["first_step_mean"],
        "exact_median": result["exact"]["first_step_median"],
        "classical_mean": result["classical"]["first_step_mean"],
        "classical_median": result["classical"]["first_step_median"],
        "images_earlier": result["first_step_gain"]["images_earlier"],
        "images_later": result["first_step_gain"]["images_later"],
        "mean_steps_saved": result["first_step_gain"]["mean_steps_saved"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data", help="where the two inputs (2 MB) are kept"
    )
    parser.add_argument(
        "--csv", type=Path, help="also write the number of images per first certified iteration"
    )
    args = parser.parse_args()

    network = load_network(CHECKPOINT.fetch(args.data))
    images = load_images(TEST_IMAGES.fetch(args.data))
    first, windows, changed = follow(network, images)
    result = summarize(first)

    print(f"\nmonDEQ on {len(images):,} MNIST test images, contraction bound q = {LIPSCHITZ_BOUND}")
    print(f"Iteration at which the class is first certified for the next {STEPS} iterates:\n")
    print("  bound       mean   median")
    for bound in BOUNDS:
        print(f"  {bound:9s} {result[bound + '_mean']:6.3f} {result[bound + '_median']:8.0f}")
    print(
        f"\nThe exact bound is earlier on {result['images_earlier']:,} images and later on "
        f"{result['images_later']}.\nAveraged over all images, it is "
        f"{result['mean_steps_saved']:.3f} iterations earlier."
    )
    print(
        f"The class changed in {changed} of the {windows:,} certified windows that ended "
        "within this run."
    )

    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["iteration", *BOUNDS])
            for k in range(1, max(f.max() for f in first.values()) + 1):
                writer.writerow([k, *(int((first[bound] == k).sum()) for bound in BOUNDS)])

    expected = published()
    if not all(np.isclose(result[key], expected[key], rtol=1e-12) for key in expected):
        sys.exit(f"These values differ from the published record: {expected}")
    if changed:
        sys.exit("A certified class changed, which the theorem rules out.")
    print("The iteration counts match the published record.")


if __name__ == "__main__":
    main()
