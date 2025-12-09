from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List, Dict, Any


def write_report(
    report_path: str | Path,
    metadata: Dict[str, Any],
    blocks: List[Dict[str, Any]],
    ordinances: List[Dict[str, Any]],
) -> None:
    """Create a short human-friendly report."""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    role_counts = Counter(b.get("role", "text") for b in blocks)
    layout_counts = Counter(b.get("layout_category", "unknown") for b in blocks)
    avg_conf = average([b.get("ocr_confidence") for b in blocks if b.get("ocr_confidence") is not None])
    low_conf_blocks = [b for b in blocks if (b.get("ocr_confidence") or 0) < 50]

    lines = [
        f"# OCR Report: {Path(metadata.get('source_file', '')).name}",
        "",
        "## Metadata",
        f"- Publication: {metadata.get('publication_name')}",
        f"- Issue date: {metadata.get('issue_date')}",
        f"- Page number: {metadata.get('page_number')}",
        f"- Deskew angle: {metadata.get('preprocessing', {}).get('deskew_angle_degrees')}",
        "",
        "## Blocks",
        f"- Total blocks: {len(blocks)}",
        f"- Role counts: {dict(role_counts)}",
        f"- Layout categories: {dict(layout_counts)}",
        f"- Average OCR confidence: {round(avg_conf, 2) if avg_conf is not None else 'n/a'}",
        f"- Low-confidence blocks (<50): {len(low_conf_blocks)}",
        "",
        "## Ordinance Extraction",
        f"- Ordinances detected: {len(ordinances)}",
    ]

    for idx, ord_obj in enumerate(ordinances):
        lines.append(f"  - [{idx}] Title: {ord_obj.get('title')}")
        lines.append(f"    Sections captured: {len(ord_obj.get('sections', []))}")
        lines.append(f"    Penalties captured: {len(ord_obj.get('penalties', []))}")

    if low_conf_blocks:
        lines.append("")
        lines.append("## Low-confidence block snippets")
        for b in low_conf_blocks[:5]:
            snippet = (b.get("text") or "")[:200]
            lines.append(f"- {snippet} (conf={b.get('ocr_confidence')})")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def average(values: List[float]) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)
