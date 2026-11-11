"""Exercise corruption and missing-data failures using real temporary files."""

import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ReleaseFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.artifact = self.root / "artifact"
        self.artifact.mkdir()
        (self.artifact / "certificate.json").write_bytes(b'{"bound": "1/5"}\n')
        self.trace_name = "artifacts/mondeq_mnist10k_traces.npz"
        self.trace_bytes = b"a small stand-in for the published trace\n"
        self.trace = self.artifact / self.trace_name
        self.archive = self.root / "data.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(self.trace_name, self.trace_bytes)
            # A download must extract only the named trajectory.
            archive.writestr("../outside.txt", b"must not be extracted")
            archive.writestr("certificate.json", b"must not replace the certificate")
        manifest = {"files": {
            "certificate.json": digest((self.artifact / "certificate.json").read_bytes()),
            self.trace_name: digest(self.trace_bytes),
        }}
        self.manifest = self.artifact / "release_manifest.json"
        self.manifest.write_text(json.dumps(manifest))
        self.metadata = {
            "artifact_manifest_sha256": digest(self.manifest.read_bytes()),
            "artifact_manifest_entries": 2,
            "optional_trace": {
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
        (self.root / "provenance.json").write_text(json.dumps(self.metadata))

    def implementation(self, name):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise
            self.fail(f"The {name} entry point has not been implemented")


class ArtifactVerificationTests(ReleaseFixture):
    # These fail if verification silently ignores missing or modified evidence.
    def test_theory_accepts_only_the_explicitly_optional_missing_trace(self):
        module = self.implementation("artifact_utils")
        result = module.verify_artifact(self.root)
        self.assertEqual(result["verified_files"], 1)
        self.assertEqual(result["missing_optional"], [self.trace_name])

    def test_application_audit_requires_the_trace(self):
        module = self.implementation("artifact_utils")
        with self.assertRaisesRegex(module.ReleaseError, "fetch_data.py"):
            module.verify_artifact(self.root, require_data=True)

    def test_missing_certificate_is_an_error(self):
        module = self.implementation("artifact_utils")
        (self.artifact / "certificate.json").unlink()
        with self.assertRaisesRegex(module.ReleaseError, "certificate.json"):
            module.verify_artifact(self.root)

    def test_modified_certificate_is_an_error(self):
        module = self.implementation("artifact_utils")
        (self.artifact / "certificate.json").write_bytes(b'{"bound": "1/4"}\n')
        with self.assertRaisesRegex(module.ReleaseError, "certificate.json"):
            module.verify_artifact(self.root)

    def test_rewriting_manifest_hashes_does_not_hide_a_modified_certificate(self):
        module = self.implementation("artifact_utils")
        certificate = self.artifact / "certificate.json"
        certificate.write_bytes(b"changed")
        manifest = json.loads(self.manifest.read_text())
        manifest["files"]["certificate.json"] = digest(certificate.read_bytes())
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(module.ReleaseError, "manifest"):
            module.verify_artifact(self.root)

    def test_present_but_corrupt_trace_is_not_treated_as_optional(self):
        module = self.implementation("artifact_utils")
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"bad trace")
        with self.assertRaisesRegex(module.ReleaseError, "mondeq_mnist10k_traces"):
            module.verify_artifact(self.root)

    def test_complete_artifact_verifies_every_manifest_entry(self):
        module = self.implementation("artifact_utils")
        self.trace.parent.mkdir()
        self.trace.write_bytes(self.trace_bytes)
        result = module.verify_artifact(self.root, require_data=True)
        self.assertEqual(result, {"verified_files": 2, "missing_optional": []})


class DataInstallationTests(ReleaseFixture):
    # These fail if downloads are accepted without checking both checksums,
    # extract arbitrary archive members, or overwrite existing local data.
    def test_installs_only_the_requested_verified_trace(self):
        module = self.implementation("fetch_data")
        certificate_before = (self.artifact / "certificate.json").read_bytes()
        result = module.ensure_trace(self.root, archive=self.archive)
        self.assertEqual(result, self.trace)
        self.assertEqual(self.trace.read_bytes(), self.trace_bytes)
        self.assertEqual((self.artifact / "certificate.json").read_bytes(), certificate_before)
        self.assertFalse((self.root / "outside.txt").exists())

    def test_corrupt_archive_leaves_no_installed_trace(self):
        module = self.implementation("fetch_data")
        content = bytearray(self.archive.read_bytes())
        content[15] ^= 1
        self.archive.write_bytes(content)
        with self.assertRaisesRegex(module.ReleaseError, "archive.*SHA-256"):
            module.ensure_trace(self.root, archive=self.archive)
        self.assertFalse(self.trace.exists())

    def test_wrong_member_hash_leaves_no_installed_trace(self):
        module = self.implementation("fetch_data")
        self.metadata["optional_trace"]["sha256"] = "0" * 64
        self.write_metadata()
        with self.assertRaisesRegex(module.ReleaseError, "trace.*SHA-256"):
            module.ensure_trace(self.root, archive=self.archive)
        self.assertFalse(self.trace.exists())

    def test_existing_wrong_trace_is_preserved_and_rejected(self):
        module = self.implementation("fetch_data")
        self.trace.parent.mkdir()
        self.trace.write_bytes(b"local result")
        with self.assertRaisesRegex(module.ReleaseError, "existing"):
            module.ensure_trace(self.root, archive=self.archive)
        self.assertEqual(self.trace.read_bytes(), b"local result")

    def test_existing_correct_trace_needs_no_archive_or_network(self):
        module = self.implementation("fetch_data")
        self.trace.parent.mkdir()
        self.trace.write_bytes(self.trace_bytes)
        self.archive.unlink()
        self.assertEqual(module.ensure_trace(self.root), self.trace)

    def test_download_path_works_with_a_real_local_url(self):
        module = self.implementation("fetch_data")
        self.assertEqual(module.ensure_trace(self.root), self.trace)
        self.assertEqual(self.trace.read_bytes(), self.trace_bytes)

    def test_missing_archive_member_gives_an_actionable_error(self):
        module = self.implementation("fetch_data")
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("wrong.npz", self.trace_bytes)
        self.metadata["data_download"]["bytes"] = self.archive.stat().st_size
        self.metadata["data_download"]["sha256"] = digest(self.archive.read_bytes())
        self.write_metadata()
        with self.assertRaisesRegex(module.ReleaseError, "missing.*mondeq_mnist10k_traces"):
            module.ensure_trace(self.root, archive=self.archive)
        self.assertFalse(self.trace.exists())


if __name__ == "__main__":
    unittest.main()
