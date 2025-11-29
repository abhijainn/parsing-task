from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


PIPELINE_VERSION = "0.1.0"


@dataclass
class Metadata:
    publication_name: str
    issue_date: str | None
    page_number: str | None
    source_file: str
    preprocessing: Dict[str, Any]
    ocr: Dict[str, Any]


def assemble_output(
    metadata: Metadata,
    blocks: List[Dict[str, Any]],
    ordinances: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return final JSON-friendly payload."""
    full_text = "\n".join(b.get("text", "") for b in sorted(blocks, key=lambda b: b.get("reading_order", 0)))
    return {
        "metadata": {
            "publication_name": metadata.publication_name,
            "issue_date": metadata.issue_date,
            "page_number": metadata.page_number,
            "source_file": metadata.source_file,
            "pipeline_version": PIPELINE_VERSION,
            "preprocessing": metadata.preprocessing,
            "ocr": metadata.ocr,
        },
        "full_text": full_text,
        "blocks": blocks,
        "assets": [],
        "ordinances": ordinances,
    }
