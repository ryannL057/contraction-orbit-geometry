"""Check that the published supplement in this checkout is complete and unchanged."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class ReleaseError(RuntimeError):
    """A published file is missing or differs from its recorded content."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_provenance(root: Path = ROOT) -> dict:
    return json.loads((root / "scripts/provenance.json").read_text(encoding="utf-8"))


def supplement_path(root: Path, name: str) -> Path:
    base = (root / "supplement").resolve()
    path = base / name
    if not path.resolve().is_relative_to(base):
        raise ReleaseError(f"Path escapes the supplement: {name}")
    return path


def verify_files(root: Path = ROOT, *, require_data: bool = False) -> dict:
    """Hash every published file. Only the 64 MB trajectory archive may be absent."""
    record = load_provenance(root)
    manifest_path = root / "supplement/release_manifest.json"
    if sha256(manifest_path) != record["manifest"]["sha256"]:
        raise ReleaseError("The supplement's manifest has changed.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    if len(manifest) != record["manifest"]["entries"]:
        raise ReleaseError("The supplement's manifest has an unexpected number of files.")
    optional = record["trajectories"]["path"]
    if manifest.get(optional) != record["trajectories"]["sha256"]:
        raise ReleaseError("The trajectory hash is inconsistent with the manifest.")

    verified, missing = 0, []
    for name, expected in sorted(manifest.items()):
        path = supplement_path(root, name)
        if not path.is_file():
            if name == optional and not path.exists() and not path.is_symlink():
                if require_data:
                    raise ReleaseError(
                        "The trajectories are missing. Run: python scripts/fetch_data.py"
                    )
                missing.append(name)
                continue
            raise ReleaseError(f"Missing published file: {name}")
        if sha256(path) != expected:
            raise ReleaseError(f"SHA-256 mismatch: {name}")
        verified += 1
    return {"verified": verified, "missing": missing}
