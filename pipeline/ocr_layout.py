from __future__ import annotations

import os
from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image
import pytesseract
from pytesseract import Output

from .utils import ensure_dir

# Prefer user-provided env var, then common Windows installs (requested default first).
DEFAULT_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def resolve_tesseract_cmd() -> str | None:
    """Pick a tesseract executable path if available."""
    env_override = os.environ.get("TESSERACT_CMD")
    if env_override and Path(env_override).exists():
        return env_override
    for candidate in DEFAULT_TESSERACT_PATHS:
        if Path(candidate).exists():
            return candidate
    return None


# Configure pytesseract on import if possible.
resolved_cmd = resolve_tesseract_cmd()
if resolved_cmd:
    pytesseract.pytesseract.tesseract_cmd = resolved_cmd


def check_tesseract() -> str:
    """Return tesseract version string or raise if unavailable."""
    resolved = resolve_tesseract_cmd()
    if resolved:
        pytesseract.pytesseract.tesseract_cmd = resolved

    try:
        version = str(pytesseract.get_tesseract_version())
    except (OSError, pytesseract.TesseractNotFoundError) as exc:
        attempted = resolved or DEFAULT_TESSERACT_PATHS[0]
        raise RuntimeError(
            "Tesseract is required. Set env TESSERACT_CMD to the executable, "
            f"or install it at one of: {DEFAULT_TESSERACT_PATHS}. "
            f"Last attempted: {attempted}"
        ) from exc
    return version


def run_ocr(
    image_path: str | Path,
    tsv_output_path: str | Path,
    psm: int = 4,
    oem: int = 1,
) -> dict:
    """
    Run Tesseract OCR with TSV output and return parsed rows.
    """
    check_tesseract()

    image_path = Path(image_path)
    tsv_output_path = Path(tsv_output_path)
    ensure_dir(tsv_output_path.parent)

    img = Image.open(image_path)
    config = f"--psm {psm} --oem {oem}"
    tsv_string = pytesseract.image_to_data(img, config=config, output_type=Output.STRING)
    tsv_output_path.write_text(tsv_string, encoding="utf-8")

    data = pytesseract.image_to_data(img, config=config, output_type=Output.DICT)
    rows: List[Dict[str, Any]] = []
    for i in range(len(data["text"])):
        text = data["text"][i]
        conf_raw = data["conf"][i]
        conf = None
        try:
            conf = float(conf_raw) if conf_raw != "-1" else None
        except ValueError:
            conf = None
        rows.append(
            {
                "level": int(data["level"][i]),
                "page_num": int(data["page_num"][i]),
                "block_num": int(data["block_num"][i]),
                "par_num": int(data["par_num"][i]),
                "line_num": int(data["line_num"][i]),
                "word_num": int(data["word_num"][i]),
                "left": int(data["left"][i]),
                "top": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i]),
                "conf": conf,
                "text": text,
            }
        )

    return {
        "tsv_file": str(tsv_output_path),
        "psm": psm,
        "oem": oem,
        "rows": rows,
        "image_size": img.size,
    }


def detect_layout_cv(image_path: str | Path) -> List[Dict[str, Any]]:
    """
    Lightweight OpenCV-based page segmentation producing layout-like blocks.
    Categories: text, image (graphics/maps/photos). Scores are heuristic.
    """
    image_path = Path(image_path)
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Failed to read image for layout detection: {image_path}")

    # Adaptive threshold and dilation to fuse text lines into paragraphs.
    blur = cv2.medianBlur(gray, 3)
    binary = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 10
    )
    kernel_text = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    dilated = cv2.dilate(binary, kernel_text, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape[:2]
    min_area = max(2000, int(width * height * 0.0003))

    layout_blocks: List[Dict[str, Any]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < min_area or w < 20 or h < 15:
            continue

        region_bin = binary[y : y + h, x : x + w]
        region_gray = gray[y : y + h, x : x + w]
        white_ratio = float(cv2.countNonZero(region_bin)) / float(area)
        intensity_std = float(np.std(region_gray))
        aspect = w / max(1.0, float(h))

        # Heuristic classification: dense/varied regions -> image; otherwise text.
        label = "text"
        score = 0.6
        if white_ratio > 0.55 or intensity_std > 55 or area > width * height * 0.12:
            label = "image"
            score = 0.72
        elif white_ratio < 0.06:
            # Likely noise or solid background; skip.
            continue
        elif aspect > 5 and h < 30:
            # Long rule lines; treat as separator, skip.
            continue

        layout_blocks.append(
            {
                "block_num": None,  # will be assigned later
                "bbox": {"left": x, "top": y, "width": w, "height": h},
                "category": label,
                "score": score,
            }
        )

    layout_blocks = sorted(
        layout_blocks, key=lambda b: (b["bbox"]["top"], b["bbox"]["left"])
    )
    for idx, block in enumerate(layout_blocks, start=1):
        block["block_num"] = idx
    return layout_blocks


def run_layout_ocr(
    image_path: str | Path,
    tsv_output_path: str | Path,
    psm: int = 6,
    oem: int = 1,
) -> dict:
    """
    Run OpenCV-based layout detection, then OCR each region with Tesseract.
    Produces word-level rows aligned to the original page coordinates.
    """
    check_tesseract()

    image_path = Path(image_path)
    tsv_output_path = Path(tsv_output_path)
    ensure_dir(tsv_output_path.parent)

    img = Image.open(image_path).convert("RGB")
    layout_blocks = detect_layout_cv(image_path)

    # If segmentation fails, fall back to plain OCR on the whole page.
    if not layout_blocks:
        return run_ocr(image_path, tsv_output_path, psm=psm, oem=oem)

    rows: List[Dict[str, Any]] = []
    config = f"--psm {psm} --oem {oem}"

    for layout_block in layout_blocks:
        block_num = layout_block["block_num"]
        x1 = layout_block["bbox"]["left"]
        y1 = layout_block["bbox"]["top"]
        w = layout_block["bbox"]["width"]
        h = layout_block["bbox"]["height"]
        x2 = x1 + w
        y2 = y1 + h

        crop = img.crop((x1, y1, x2, y2))
        data = pytesseract.image_to_data(crop, config=config, output_type=Output.DICT)

        for i in range(len(data["text"])):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            conf_raw = data["conf"][i]
            try:
                conf = float(conf_raw) if conf_raw != "-1" else None
            except ValueError:
                conf = None

            rows.append(
                {
                    "level": int(data["level"][i]),
                    "page_num": 1,
                    "block_num": block_num,
                    "par_num": int(data.get("par_num", [1])[i]) if isinstance(data.get("par_num"), list) else 1,
                    "line_num": int(data["line_num"][i]),
                    "word_num": int(data["word_num"][i]),
                    "left": x1 + int(data["left"][i]),
                    "top": y1 + int(data["top"][i]),
                    "width": int(data["width"][i]),
                    "height": int(data["height"][i]),
                    "conf": conf,
                    "text": text,
                    "layout_category": layout_block.get("category"),
                    "layout_score": layout_block.get("score"),
                }
            )

    _write_rows_tsv(rows, tsv_output_path)

    return {
        "tsv_file": str(tsv_output_path),
        "psm": psm,
        "oem": oem,
        "rows": rows,
        "image_size": img.size,
        "layout_blocks": layout_blocks,
        "layout_model": "cv-contour-v1",
    }


def _write_rows_tsv(rows: List[Dict[str, Any]], tsv_output_path: Path) -> None:
    """Persist a TSV roughly matching Tesseract's format for inspection."""
    headers = [
        "level",
        "page_num",
        "block_num",
        "par_num",
        "line_num",
        "word_num",
        "left",
        "top",
        "width",
        "height",
        "conf",
        "text",
        "layout_category",
        "layout_score",
    ]
    lines = ["\t".join(headers)]
    for r in rows:
        values = [
            str(r.get("level", "")),
            str(r.get("page_num", "")),
            str(r.get("block_num", "")),
            str(r.get("par_num", "")),
            str(r.get("line_num", "")),
            str(r.get("word_num", "")),
            str(r.get("left", "")),
            str(r.get("top", "")),
            str(r.get("width", "")),
            str(r.get("height", "")),
            "" if r.get("conf") is None else str(r.get("conf")),
            (r.get("text") or "").replace("\t", " "),
            str(r.get("layout_category", "")),
            "" if r.get("layout_score") is None else str(r.get("layout_score")),
        ]
        lines.append("\t".join(values))

    tsv_output_path.write_text("\n".join(lines), encoding="utf-8")


def run_ocr_auto(
    image_path: str | Path,
    tsv_output_path: str | Path,
    prefer_layout: bool = True,
) -> dict:
    """
    Try LayoutParser-based OCR; on failure, fall back to plain Tesseract OCR.
    """
    if prefer_layout:
        try:
            return run_layout_ocr(image_path, tsv_output_path)
        except Exception as exc:
            print(f"[warn] LayoutParser unavailable or failed ({exc}); falling back to Tesseract-only OCR.")
    return run_ocr(image_path, tsv_output_path)
