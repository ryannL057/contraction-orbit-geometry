"""Check the unchanged publication artifact before running its programs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


class ReleaseError(RuntimeError):
    """A required release file is missing or differs from its recorded content."""


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_provenance(root: Path = ROOT) -> dict:
    return json.loads((root / "provenance.json").read_text(encoding="utf-8"))


def artifact_path(root: Path, name: str) -> Path:
    base = (root / "artifact").resolve()
    path = base / name
    if not path.resolve().is_relative_to(base):
        raise ReleaseError(f"Artifact path escapes its directory: {name}")
    return path


def verify_artifact(root: Path = ROOT, *, require_data: bool = False) -> dict:
    """Verify every manifest entry, allowing only the named absent large trace."""
    metadata = load_provenance(root)
    manifest_path = root / "artifact" / "release_manifest.json"
    if sha256(manifest_path) != metadata["artifact_manifest_sha256"]:
        raise ReleaseError("The original release manifest has changed.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    if len(manifest) != metadata["artifact_manifest_entries"]:
        raise ReleaseError("The release manifest has an unexpected file count.")
    optional = metadata["optional_trace"]["path"]
    if manifest.get(optional) != metadata["optional_trace"]["sha256"]:
        raise ReleaseError("The optional trace is inconsistent with the release manifest.")
    verified = 0
    missing = []
    for name, expected in sorted(manifest.items()):
        path = artifact_path(root, name)
        if not path.is_file():
            if name == optional and not path.exists() and not path.is_symlink():
                if require_data:
                    raise ReleaseError("The archived trace is missing. Run: python fetch_data.py")
                missing.append(name)
                continue
            raise ReleaseError(f"Missing required artifact file: {name}")
        if sha256(path) != expected:
            raise ReleaseError(f"Artifact SHA-256 mismatch: {name}")
        verified += 1
    return {"verified_files": verified, "missing_optional": missing}
