#!/usr/bin/env python3
"""Check the published supplement, then run its own verification programs.

theory   exact certificates and identities behind the theorems (seconds; the default)
audit    also the archived experiment records; needs scripts/fetch_data.py and the
         packages in supplement/requirements_supplement.txt
files    only the SHA-256 digests of the published files

The programs run in a temporary copy, because some of them write their records again.
"""

import argparse
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from release_files import ROOT, ReleaseError, verify_files

PACKAGES = {"theory": ("sympy", "mpmath"), "audit": ("sympy", "mpmath", "numpy", "torch")}
INSTALL = {"theory": '-e ".[paper]"', "audit": "-r supplement/requirements_supplement.txt"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", nargs="?", choices=("theory", "audit", "files"), default="theory")
    parser.add_argument(
        "--require-data", action="store_true", help="fail if the trajectories are absent"
    )
    args = parser.parse_args()

    try:
        result = verify_files(require_data=args.require_data or args.mode == "audit")
    except (ReleaseError, OSError, ValueError, KeyError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        return 1
    print(f"{result['verified']} published files match their SHA-256 digests.", flush=True)
    if result["missing"]:
        print("The optional 64 MB trajectory archive is not installed.", flush=True)
    if args.mode == "files":
        return 0

    missing = [name for name in PACKAGES[args.mode] if find_spec(name) is None]
    if missing:
        install = f"python -m pip install {INSTALL[args.mode]}"
        print(f"Missing packages: {', '.join(missing)}. Run: {install}", file=sys.stderr)
        return 1

    command = [sys.executable, "run_supplement.py"]
    if args.mode == "theory":
        command.append("--theory-only")
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "supplement"
        # copyfile leaves permissions behind, so a read-only checkout works too
        shutil.copytree(ROOT / "supplement", copy, copy_function=shutil.copyfile)
        return subprocess.run(command, cwd=copy).returncode


if __name__ == "__main__":
    raise SystemExit(main())
