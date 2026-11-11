#!/usr/bin/env python3
"""Verify and repackage the exact released supplementary snapshot, without Git."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--output', type=Path, default=HERE/'dist/Supplementary_materials.zip')
    args = parser.parse_args()
    manifest = json.loads((HERE/'release_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = HERE/name
        if not path.is_file() or digest(path) != expected:
            raise SystemExit('Release content differs from manifest: '+name)
    if args.verify_only:
        print(f"Verified {len(manifest['files'])} released files by SHA-256.")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted([*manifest['files'], 'release_manifest.json']):
            info = zipfile.ZipInfo(name, date_time=(1980,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (HERE/name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(json.dumps({'output':str(args.output), 'sha256':digest(args.output), 'files':len(manifest['files'])}))


if __name__ == '__main__': main()
