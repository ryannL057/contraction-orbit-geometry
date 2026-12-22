"""Missing, modified and corrupted release files must be rejected."""

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import fetch_data
from release_files import ReleaseError, verify_files


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ReleaseFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.supplement = self.root / "supplement"
        self.supplement.mkdir()
        (self.root / "scripts").mkdir()
        (self.supplement / "certificate.json").write_bytes(b'{"bound": "1/5"}\n')
        self.trace_name = "artifacts/mondeq_mnist10k_traces.npz"
        self.trace_bytes = b"a small stand-in for the published trace\n"
        self.trace = self.supplement / self.trace_name
        self.archive = self.root / "data.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(self.trace_name, self.trace_bytes)
            # A download must extract only the named trajectory.
            archive.writestr("../outside.txt", b"must not be extracted")
            archive.writestr("certificate.json", b"must not replace the certificate")
        manifest = {
            "files": {
                "certificate.json": digest((self.supplement / "certificate.json").read_bytes()),
                self.trace_name: digest(self.trace_bytes),
            }
        }
        self.manifest = self.supplement / "release_manifest.json"
        self.manifest.write_text(json.dumps(manifest))
        self.metadata = {
            "manifest": {"sha256": digest(self.manifest.read_bytes()), "entries": 2},
            "trajectories": {
                "path": self.trace_name,
                "sha256": digest(self.trace_bytes),
                "bytes": len(self.trace_bytes),
            },
            "data_download": {
                "url": self.archive.as_uri(),
                "filename": self.archive.name,
                "bytes": self.archive.stat().st_size,
                "sha256": digest(self.archive.read_bytes()),
            },
        }
        self.write_metadata()

    def write_metadata(self):
        (self.root / "scripts/provenance.json").write_text(json.dumps(self.metadata))


class PublishedFileTests(ReleaseFixture):
    def test_theory_accepts_only_the_explicitly_optional_missing_trace(self):
        result = verify_files(self.root)
        self.assertEqual(result["verified"], 1)
        self.assertEqual(result["missing"], [self.trace_name])

    def test_application_audit_requires_the_trace(self):
        with self.assertRaisesRegex(ReleaseError, "fetch_data.py"):
            verify_files(self.root, require_data=True)

    def test_missing_certificate_is_an_error(self):
        (self.supplement / "certificate.json").unlink()
        with self.assertRaisesRegex(ReleaseError, "certificate.json"):
            verify_files(self.root)

    def test_modified_certificate_is_an_error(self):
        (self.supplement / "certificate.json").write_bytes(b'{"bound": "1/4"}\n')
        with self.assertRaisesRegex(ReleaseError, "certificate.json"):
            verify_files(self.root)

    def test_rewriting_manifest_hashes_does_not_hide_a_modified_certificate(self):
        certificate = self.supplement / "certificate.json"
        certificate.write_bytes(b"changed")
        manifest = json.loads(self.manifest.read_text())
        manifest["files"]["certificate.json"] = digest(certificate.read_bytes())
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ReleaseError, "manifest"):
            verify_files(self.root)

    def test_present_but_corrupt_trace_is_not_treated_as_optional(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"bad trace")
        with self.assertRaisesRegex(ReleaseError, "mondeq_mnist10k_traces"):
            verify_files(self.root)

    def test_complete_supplement_verifies_every_entry(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(self.trace_bytes)
        result = verify_files(self.root, require_data=True)
        self.assertEqual(result, {"verified": 2, "missing": []})


class DataInstallationTests(ReleaseFixture):
    def test_installs_only_the_requested_verified_trace(self):
        certificate_before = (self.supplement / "certificate.json").read_bytes()
        result = fetch_data.ensure_trace(self.root, archive=self.archive)
        self.assertEqual(result, self.trace)
        self.assertEqual(self.trace.read_bytes(), self.trace_bytes)
        self.assertEqual((self.supplement / "certificate.json").read_bytes(), certificate_before)
        self.assertFalse((self.root / "outside.txt").exists())

    def test_corrupt_archive_leaves_no_installed_trace(self):
        content = bytearray(self.archive.read_bytes())
        content[15] ^= 1
        self.archive.write_bytes(content)
        with self.assertRaisesRegex(ReleaseError, "archive.*SHA-256"):
            fetch_data.ensure_trace(self.root, archive=self.archive)
        self.assertFalse(self.trace.exists())

    def test_wrong_member_hash_leaves_no_installed_trace(self):
        self.metadata["trajectories"]["sha256"] = "0" * 64
        self.write_metadata()
        with self.assertRaisesRegex(ReleaseError, "trace.*SHA-256"):
            fetch_data.ensure_trace(self.root, archive=self.archive)
        self.assertFalse(self.trace.exists())

    def test_existing_wrong_trace_is_preserved_and_rejected(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"local result")
        with self.assertRaisesRegex(ReleaseError, "existing"):
            fetch_data.ensure_trace(self.root, archive=self.archive)
        self.assertEqual(self.trace.read_bytes(), b"local result")

    def test_existing_correct_trace_needs_no_archive_or_network(self):
        self.trace.parent.mkdir()
        self.trace.write_bytes(self.trace_bytes)
        self.archive.unlink()
        self.assertEqual(fetch_data.ensure_trace(self.root), self.trace)

    def test_download_path_works_with_a_real_local_url(self):
        self.assertEqual(fetch_data.ensure_trace(self.root), self.trace)
        self.assertEqual(self.trace.read_bytes(), self.trace_bytes)

    def test_missing_archive_member_gives_an_actionable_error(self):
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("wrong.npz", self.trace_bytes)
        self.metadata["data_download"]["bytes"] = self.archive.stat().st_size
        self.metadata["data_download"]["sha256"] = digest(self.archive.read_bytes())
        self.write_metadata()
        with self.assertRaisesRegex(ReleaseError, "missing.*mondeq_mnist10k_traces"):
            fetch_data.ensure_trace(self.root, archive=self.archive)
        self.assertFalse(self.trace.exists())


if __name__ == "__main__":
    unittest.main()
