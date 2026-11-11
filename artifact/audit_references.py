"""Validate the static reference audit and the rendered bibliography."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlparse


HERE = Path(__file__).resolve().parent
SCHEMA_VERSION = 2


def https_host(value: object) -> str:
    """Return the hostname of an absolute HTTPS URL, or an empty string."""

    parsed = urlparse(str(value))
    if parsed.scheme != "https" or not parsed.netloc:
        return ""
    return parsed.hostname or ""


def bib_keys(text: str) -> set[str]:
    return set(re.findall(r"^@\w+\{([^,]+),", text, flags=re.MULTILINE))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--bbl",
        type=Path,
        action="append",
        default=[],
        help="rendered bibliography to inspect; repeat for multiple files",
    )
    args = parser.parse_args()

    keys = bib_keys((HERE / "references_b.bib").read_text(encoding="utf-8"))
    with (HERE / "artifacts/reference_metadata_audit.json").open(encoding="utf-8") as handle:
        audit = json.load(handle)
    entries = audit["entries"]
    if audit["schema_version"] != SCHEMA_VERSION or audit["entry_count"] != len(keys):
        raise AssertionError("reference audit schema or count drift")
    if set(entries) != keys:
        raise AssertionError(
            f"reference audit key drift: missing={sorted(keys - set(entries))}; "
            f"extra={sorted(set(entries) - keys)}"
        )
    for key, entry in entries.items():
        if entry.get("status") != "verified":
            raise AssertionError(f"reference not verified: {key}")
        primary_host = https_host(entry.get("source"))
        crosscheck_host = https_host(entry.get("crosscheck_source"))
        if not primary_host or not crosscheck_host:
            raise AssertionError(f"reference lacks two HTTPS metadata sources: {key}")
        if primary_host == crosscheck_host:
            raise AssertionError(f"reference metadata sources share one host: {key}")
        fields = entry.get("verified_fields")
        if not isinstance(fields, list) or not fields or not all(
            isinstance(field, str) and field.strip() for field in fields
        ):
            raise AssertionError(f"reference lacks verified fields: {key}")
        if not https_host(entry.get("claim_source")):
            raise AssertionError(f"reference lacks HTTPS claim evidence: {key}")
        for field in ("claim_locator", "supported_claim"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise AssertionError(f"reference lacks {field}: {key}")

    forbidden = {
        "Proceedings of the Proceedings": "duplicated proceedings prefix",
        "A.m. Farahmand": "abnormal given-name initials",
    }
    # Since October 2026 the article and Document S1 carry separate lists:
    # every rendered entry must be a verified key, and together the rendered
    # lists must cover every verified key.
    rendered = set()
    for supplied in args.bbl:
        path = supplied if supplied.is_absolute() else HERE / supplied
        text = path.read_text(encoding="utf-8")
        items = re.findall(r"\\bibitem(?:\[[^]]*\])?\{([^}]+)\}", text)
        if len(items) != len(set(items)):
            raise AssertionError(f"{path.name}: duplicated rendered reference")
        unknown = set(items) - set(keys)
        if unknown:
            raise AssertionError(f"{path.name}: rendered references lack verified metadata: {sorted(unknown)}")
        rendered.update(items)
        for token, description in forbidden.items():
            if token.lower() in text.lower():
                raise AssertionError(f"{path.name}: {description}: {token}")
    if args.bbl and rendered != set(keys):
        raise AssertionError(f"rendered lists do not cover the verified entries: {sorted(set(keys) - rendered)}")
    print(f"Reference audit passed ({len(keys)} verified entries, {len(args.bbl)} rendered files).")


if __name__ == "__main__":
    main()
