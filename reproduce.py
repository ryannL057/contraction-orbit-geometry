#!/usr/bin/env python3
"""Verify the published artifact, then run its theory checks or archived audit."""

import argparse
import subprocess
import sys

from artifact_utils import ROOT, ReleaseError, verify_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("theory", "audit", "verify"), default="theory")
    parser.add_argument("--require-data", action="store_true", help="also require the optional archived trajectory")
    args = parser.parse_args()
    try:
        result = verify_artifact(require_data=args.require_data or args.mode == "audit")
    except (ReleaseError, OSError, ValueError, KeyError) as error:
        print(f"Artifact verification failed: {error}", file=sys.stderr)
        return 1
    print(f"Verified {result['verified_files']} original artifact files by SHA-256.", flush=True)
    if result["missing_optional"]:
        print("The optional monDEQ trajectory is absent; theory verification does not need it.", flush=True)
    if args.mode == "verify":
        return 0
    command = [sys.executable, str(ROOT / "artifact" / "run_supplement.py")]
    if args.mode == "theory":
        command.append("--theory-only")
    return subprocess.run(command, cwd=ROOT / "artifact").returncode


if __name__ == "__main__":
    raise SystemExit(main())
