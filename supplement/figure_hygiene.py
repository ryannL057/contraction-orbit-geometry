"""Strip generator provenance from the SVG figures before they ship.

Matplotlib writes a Creative Commons RDF block into every SVG naming its own
version and the render date.  The supplementary archive ships those files, so
the block publishes a build date unrelated to the manuscript and trips
automated provenance scans.  Dropping it, together with the deprecated SVG 1.1
DOCTYPE, leaves every path, transform and style untouched.
"""

from __future__ import annotations

import re
from pathlib import Path

_METADATA_BLOCK = re.compile(r"[ \t]*<metadata>.*?</metadata>\n", re.DOTALL)
_DOCTYPE = re.compile(r"<!DOCTYPE svg[^>]*>\n")


def strip_svg_provenance(path: Path) -> bool:
    """Remove the RDF provenance block from ``path``; report whether it moved."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    cleaned = _DOCTYPE.sub("", _METADATA_BLOCK.sub("", text))
    if cleaned == text:
        return False
    path.write_text(cleaned, encoding="utf-8")
    return True
