from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

from .preprocess import preprocess_image
from .ocr_layout import run_layout_ocr, run_ocr_auto, check_tesseract
from .ordinance_parse import build_blocks, derive_ordinances
from .reporting import write_report
from .schema import assemble_output, Metadata
from .utils import ensure_dir, basename_stem


SCANS_DIR = Path("scans")
INTERMEDIATE_DIR = Path("outputs/intermediate")
STRUCTURED_DIR = Path("outputs/structured")
REPORTS_DIR = Path("outputs/reports")


def main() -> None:
    check_tesseract()
    scans = sorted(SCANS_DIR.glob("*.png"))
    if not scans:
        raise SystemExit("No PNG scans found under scans/.")

    for scan_path in scans:
        process_scan(scan_path)


def process_scan(scan_path: Path) -> None:
    stem = basename_stem(scan_path)
    preprocessed_path = INTERMEDIATE_DIR / "preprocessed" / f"{stem}-preprocessed.png"
    tsv_path = INTERMEDIATE_DIR / "tsv" / f"{stem}-ocr.tsv"
    layout_vis_path = INTERMEDIATE_DIR / "layout" / f"{stem}-layout.png"
    layout_json_path = INTERMEDIATE_DIR / "layout" / f"{stem}-layout.json"
    structured_path = STRUCTURED_DIR / f"{stem}.json"
    report_path = REPORTS_DIR / f"{stem}.md"

    print(f">>> Processing {scan_path.name}")
    pre_meta = preprocess_image(scan_path, preprocessed_path)
    ocr_result = run_ocr_auto(
        preprocessed_path,
        tsv_path,
        layout_vis_path=layout_vis_path,
        layout_json_path=layout_json_path,
        prefer_layout=False,
    )

    blocks = build_blocks(ocr_result["rows"], ocr_result["image_size"], ocr_result.get("layout_blocks"))
    ordinances = []

    metadata = Metadata(
        publication_name="Bakersfield Californian",
        issue_date=parse_issue_date(stem),
        page_number=parse_page_number(stem),
        source_file=str(scan_path),
        preprocessing=pre_meta,
        ocr={
            "psm": ocr_result["psm"],
            "oem": ocr_result["oem"],
            "tsv_file": ocr_result["tsv_file"],
            "layout_model": ocr_result.get("layout_model"),
        },
    )

    output = assemble_output(metadata, blocks, ordinances)
    ensure_dir(structured_path.parent)
    structured_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    write_report(report_path, output["metadata"], blocks, ordinances)
    print(f"    -> structured: {structured_path}")
    print(f"    -> report: {report_path}")
    print(f"    -> preprocessed: {preprocessed_path}")
    if layout_vis_path.exists():
        print(f"    -> layout overlay: {layout_vis_path}")
    if layout_json_path.exists():
        print(f"    -> layout json: {layout_json_path}")


def parse_issue_date(stem: str) -> str | None:
    """
    Expect patterns like bakersfield-californian-aug-31-1937-p-14.
    Returns YYYY-MM-DD string if parseable.
    """
    m = re.search(r"-([a-z]{3})-([0-9]{1,2})-([0-9]{4})-", stem, re.IGNORECASE)
    if not m:
        return None
    month_map = {
        "jan": "01",
        "feb": "02",
        "mar": "03",
        "apr": "04",
        "may": "05",
        "jun": "06",
        "jul": "07",
        "aug": "08",
        "sep": "09",
        "oct": "10",
        "nov": "11",
        "dec": "12",
    }
    mon_abbr = m.group(1).lower()
    day = int(m.group(2))
    year = m.group(3)
    month = month_map.get(mon_abbr)
    if not month:
        return None
    return f"{year}-{month}-{day:02d}"


def parse_page_number(stem: str) -> str | None:
    m = re.search(r"-p-([0-9]+)", stem, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


if __name__ == "__main__":
    main()
