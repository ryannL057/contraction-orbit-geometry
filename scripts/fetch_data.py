#!/usr/bin/env python3
"""Download and verify the published monDEQ trajectories (64 MB, optional)."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from release_files import ROOT, ReleaseError, load_provenance, sha256, supplement_path


def check_file(path: Path, expected: dict, label: str) -> None:
    if path.stat().st_size != expected["bytes"]:
        raise ReleaseError(f"{label} has the wrong size: {path.name}")
    if sha256(path) != expected["sha256"]:
        raise ReleaseError(f"{label} SHA-256 mismatch: {path.name}")


def copy_limited(source, destination, expected_size: int) -> None:
    total = 0
    while chunk := source.read(1024 * 1024):
        total += len(chunk)
        if total > expected_size:
            raise ReleaseError("The downloaded content exceeds its recorded size.")
        destination.write(chunk)
    if total != expected_size:
        raise ReleaseError("The downloaded content is incomplete.")


def ensure_trace(root: Path = ROOT, *, archive: Path | None = None) -> Path:
    """Install the trajectory file from Data S1; never replace an existing file."""
    metadata = load_provenance(root)
    trace = metadata["trajectories"]
    source = metadata["data_download"]
    target = supplement_path(root, trace["path"])
    if target.exists() or target.is_symlink():
        check_file(target, trace, "existing trace (move it aside before retrying)")
        return target

    with tempfile.TemporaryDirectory(prefix="contraction-orbit-data-") as temporary:
        if archive is None:
            archive = Path(temporary) / "data.zip"
            request = Request(source["url"], headers={"User-Agent": "contraction-orbit-geometry"})
            with urlopen(request, timeout=60) as response, archive.open("wb") as output:
                copy_limited(response, output, source["bytes"])
        check_file(archive, source, "data archive")
        with zipfile.ZipFile(archive) as data:
            try:
                member = data.getinfo(trace["path"])
            except KeyError as error:
                raise ReleaseError(f"Data archive is missing {trace['path']}") from error
            if member.file_size != trace["bytes"]:
                raise ReleaseError("The archived trace has the wrong size.")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=".trace-", delete=False
            ) as output:
                staged = Path(output.name)
                try:
                    with data.open(member) as input_stream:
                        copy_limited(input_stream, output, trace["bytes"])
                except BaseException:
                    output.close()
                    staged.unlink(missing_ok=True)
                    raise
        try:
            check_file(staged, trace, "extracted trace")
            # Both paths share a filesystem. Linking installs atomically and
            # refuses to overwrite a file created while the download was running.
            try:
                os.link(staged, target)
            except FileExistsError:
                check_file(target, trace, "existing trace")
        finally:
            staged.unlink(missing_ok=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="use a local copy of Data S1 instead of downloading it"
    )
    args = parser.parse_args()
    try:
        path = ensure_trace(archive=args.archive)
    except (ReleaseError, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"Data installation failed: {error}", file=sys.stderr)
        return 1
    print(f"Verified trajectory: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
