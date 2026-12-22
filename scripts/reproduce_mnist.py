#!/usr/bin/env python3
"""Rerun the paper's seven MNIST programs and compare the results with the paper.

Needs the packages in supplement/requirements_supplement.txt and the trajectories
installed by scripts/fetch_data.py. The network and MNIST are downloaded on first use.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path

from mnist_verification import verify_results
from release_files import ROOT, ReleaseError, sha256, verify_files

from contraction_orbits.mondeq import CHECKPOINT

PUBLISHED_THREADS = 24
REQUIREMENTS = "supplement/requirements_supplement.txt"
PACKAGES = dict(line.split("==") for line in (ROOT / REQUIREMENTS).read_text().split())


def programs(checkpoint: Path, mnist: Path, trajectories: Path, threads: int) -> list:
    """The seven programs, in order, with the settings used in the paper."""
    inputs = ["--checkpoint", str(checkpoint), "--data", str(mnist)]
    stopping = "--images 10000 --horizon 300 --batch-size 512 --budget 60".split()
    main_study = [
        *["--checkpoint", str(checkpoint), "--mnist-root", str(mnist), "--download-mnist"],
        *"--n 10000 --n-calibration 10000 --calibration-start 50000".split(),
        *"--horizon 300 --batch-size 512 --budget 60".split(),
        *"--timing-warmups 2 --timing-repeats 10".split(),
    ]
    return [
        ("reproduce_mondeq_mnist.py", main_study),
        ("measure_decision_angle.py", [*inputs, *"--images 10000 --iterations 300".split()]),
        (
            "measure_window_certification.py",
            [*inputs, "--images", "10000", "--traces", str(trajectories)],
        ),
        (
            "measure_full_pair_rule.py",
            [*inputs, *stopping, *"--timing-warmups 2 --timing-repeats 10".split()],
        ),
        (
            "measure_cached_endpoint.py",
            [*inputs, *stopping, *f"--warmups 2 --repeats 10 --threads {threads}".split()],
        ),
        ("crosscheck_spectral_high_precision.py", []),
        ("make_mondeq_figure.py", []),
    ]


def prepare_workspace(source: Path, destination: Path) -> Path:
    """Copy the programs, but no archived result, into a new directory."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"Choose a new output directory; this one already exists: {destination}"
        )
    if destination.resolve().is_relative_to(source.resolve()):
        raise ReleaseError("The replay output cannot be inside the published supplement")
    work = destination / "work"
    work.mkdir(parents=True)
    for script in source.glob("*.py"):
        shutil.copyfile(script, work / script.name)
    (work / "artifacts").mkdir()
    (work / "figs").mkdir()
    (destination / "logs").mkdir()
    return work


class Report:
    """A JSON record of the run, rewritten after every change."""

    def __init__(self, path: Path):
        self.path = path
        self.content = {"status": "running", "started_at": self.now(), "programs": []}

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def update(self, **fields) -> None:
        self.content.update(fields)
        staged = self.path.with_suffix(".json.tmp")
        staged.write_text(json.dumps(self.content, indent=2, allow_nan=False) + "\n")
        staged.replace(self.path)


def run(script: str, arguments: list, work: Path, log: Path, environment: dict) -> dict:
    started = time.monotonic()
    with log.open("wb") as stream:
        code = subprocess.run(
            [sys.executable, script, *arguments],
            cwd=work,
            env={**os.environ, **environment},
            stdout=stream,
            stderr=subprocess.STDOUT,
        ).returncode
    return {
        "program": script,
        "arguments": [argument.replace(f"{ROOT}{os.sep}", "") for argument in arguments],
        "exit_code": code,
        "seconds": round(time.monotonic() - started, 3),
    }


def replay(checkpoint: Path, data: Path, output: Path, threads: int, report: Report) -> None:
    archived = ROOT / "supplement/artifacts"
    environment = {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
    }
    plan = programs(checkpoint, data, archived / "mondeq_mnist10k_traces.npz", threads)
    for number, (script, arguments) in enumerate(plan, 1):
        log = output / "logs" / f"{number}-{Path(script).stem}.log"
        print(f"[{number}/{len(plan)}] {script}", end=" ", flush=True)
        result = run(script, arguments, output / "work", log, environment)
        report.update(programs=[*report.content["programs"], result])
        print(f"({result['seconds']:.0f} s)", flush=True)
        if result["exit_code"]:
            raise ReleaseError(f"{script} exited with {result['exit_code']}; see {log}")
    results = output / "work/artifacts"
    machine = json.loads((results / "mondeq_mnist10k.json").read_text())["environment"]
    report.update(processor=machine["cpu"], comparison=verify_results(archived, results))
    verify_files(require_data=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data", help="where the network and MNIST are kept"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "replay/mnist", help="a new directory for the results"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(PUBLISHED_THREADS, os.cpu_count() or 1),
        help=f"CPU threads for PyTorch (default: all, up to the paper's {PUBLISHED_THREADS})",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    data, output = args.data.expanduser().resolve(), args.output.expanduser().absolute()

    report = None
    try:
        verify_files(require_data=True)
        missing = [name for name in PACKAGES if find_spec(name) is None]
        if missing:
            install = f"python -m pip install -r {REQUIREMENTS}"
            raise ReleaseError(f"Missing packages: {', '.join(missing)}. Run: {install}")
        versions = {name: importlib.metadata.version(name) for name in PACKAGES}
        for name, version in versions.items():
            if version.split("+")[0] != PACKAGES[name]:
                print(f"Note: {name} {version} is installed; the paper used {PACKAGES[name]}.")
        checkpoint = CHECKPOINT.fetch(data)
        prepare_workspace(ROOT / "supplement", output)
        report = Report(output / "report.json")
        report.update(
            python=platform.python_version(),
            packages=versions,
            threads=args.threads,
            checkpoint_sha256=CHECKPOINT.sha256,
            source_manifest_sha256=sha256(ROOT / "supplement/release_manifest.json"),
        )
        replay(checkpoint, data, output, args.threads, report)
    except (Exception, KeyboardInterrupt) as error:
        message = str(error) if isinstance(error, ReleaseError) else repr(error)
        if report is not None:
            report.update(status="failed", error=message, completed_at=report.now())
        print(f"\nThe replay failed. {message}", file=sys.stderr)
        return 1
    report.update(status="passed", completed_at=report.now())
    print(f"\nEvery comparison passed. The new wall-clock times are in {report.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
