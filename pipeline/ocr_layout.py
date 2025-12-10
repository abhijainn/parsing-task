from __future__ import annotations

import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

import cv2
import json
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

    img, _, _ = load_image_with_gray(image_path)
    config = f"--dpi 300 --psm {psm} --oem {oem} -l eng"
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


def load_image_with_gray(image_path: str | Path, max_dim: int = 3200) -> Tuple[Image.Image, np.ndarray, float]:
    """
    Load image, optionally downscale to max_dim on the longer side, and return PIL RGB image,
    grayscale ndarray, and scale factor applied.
    """
    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size
    scale = 1.0
    longest = max(orig_w, orig_h)
    if longest > max_dim:
        scale = max_dim / float(longest)
        new_size = (int(orig_w * scale), int(orig_h * scale))
        img = img.resize(new_size, Image.LANCZOS)
    img_arr = np.array(img)
    gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
    return img, gray, scale


def detect_layout_cv(gray: np.ndarray) -> List[Dict[str, Any]]:
    """
    Lightweight OpenCV-based page segmentation producing layout-like blocks.
    Categories: text, image (graphics/maps/photos). Scores are heuristic.
    """
    if gray is None:
        raise RuntimeError("Failed to read image for layout detection.")

    # Adaptive threshold and dilation to fuse text lines into paragraphs.
    blur = cv2.medianBlur(gray, 3)
    binary_inv = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 10
    )  # text -> 255
    binary = cv2.bitwise_not(binary_inv)  # text -> 0 (ink)
    kernel_text = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    dilated = cv2.dilate(binary_inv, kernel_text, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape[:2]
    min_area = max(2000, int(width * height * 0.0003))

    layout_blocks: List[Dict[str, Any]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < min_area or w < 20 or h < 15:
            continue

        region_bin_inv = binary_inv[y : y + h, x : x + w]
        region_bin = binary[y : y + h, x : x + w]
        region_gray = gray[y : y + h, x : x + w]
        text_density = float(cv2.countNonZero(region_bin_inv)) / float(area)  # proportion of foreground text
        ink_density = 1.0 - float(cv2.countNonZero(region_bin)) / float(area)  # proportion of dark pixels
        intensity_std = float(np.std(region_gray))
        aspect = w / max(1.0, float(h))

        # Heuristic classification: dense/varied regions -> image; otherwise text.
        label = "text"
        score = 0.6
        if text_density < 0.02:
            # Very sparse/noise
            continue
        if text_density > 0.55 or intensity_std > 55 or area > width * height * 0.12 or ink_density > 0.6:
            label = "image"
            score = 0.72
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
    layout_vis_path: str | Path | None = None,
    layout_json_path: str | Path | None = None,
    psm: int = 6,
    oem: int = 1,
) -> dict:
    """
    Run OpenCV-based layout detection, then a single-page OCR with Tesseract.
    Words are annotated with the layout category of the region they fall into.
    """
    check_tesseract()

    image_path = Path(image_path)
    tsv_output_path = Path(tsv_output_path)
    ensure_dir(tsv_output_path.parent)

    img, gray, _scale = load_image_with_gray(image_path)
    layout_blocks = detect_layout_cv(gray)

    # If segmentation fails, fall back to plain OCR on the whole page.
    if not layout_blocks:
        return run_ocr(image_path, tsv_output_path, psm=psm, oem=oem)

    rows: List[Dict[str, Any]] = []
    config = f"--dpi 300 --psm {psm} --oem {oem} -l eng"

    data = pytesseract.image_to_data(img, config=config, output_type=Output.DICT)
    for i in range(len(data["text"])):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        conf_raw = data["conf"][i]
        try:
            conf = float(conf_raw) if conf_raw != "-1" else None
        except ValueError:
            conf = None

        left = int(data["left"][i])
        top = int(data["top"][i])
        width = int(data["width"][i])
        height = int(data["height"][i])
        cx = left + width / 2
        cy = top + height / 2

        # Find layout block containing the word center.
        layout_cat = None
        layout_score = None
        for lb in layout_blocks:
            bx = lb["bbox"]["left"]
            by = lb["bbox"]["top"]
            bw = lb["bbox"]["width"]
            bh = lb["bbox"]["height"]
            if bx <= cx <= bx + bw and by <= cy <= by + bh:
                layout_cat = lb.get("category")
                layout_score = lb.get("score")
                break

        rows.append(
            {
                "level": int(data["level"][i]),
                "page_num": 1,
                "block_num": int(data.get("block_num", [i + 1])[i]) if isinstance(data.get("block_num"), list) else int(data.get("block_num", 0) or 0),
                "par_num": int(data.get("par_num", [1])[i]) if isinstance(data.get("par_num"), list) else 1,
                "line_num": int(data["line_num"][i]),
                "word_num": int(data["word_num"][i]),
                "left": left,
                "top": top,
                "width": width,
                "height": height,
                "conf": conf,
                "text": text,
                "layout_category": layout_cat,
                "layout_score": layout_score,
            }
        )

    _write_rows_tsv(rows, tsv_output_path)

    if layout_vis_path:
        _write_layout_visualization(img, layout_blocks, Path(layout_vis_path))
    if layout_json_path:
        _write_layout_json(image_path, layout_blocks, Path(layout_json_path), img.size)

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


def _write_layout_visualization(
    image: Image.Image, layout_blocks: List[Dict[str, Any]], layout_vis_path: Path
) -> None:
    """Save an overlay image showing detected layout regions."""
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    ensure_dir(layout_vis_path.parent)

    color_map = {
        "text": (0, 200, 0),
        "image": (200, 50, 50),
    }
    for block in layout_blocks:
        x = int(block["bbox"]["left"])
        y = int(block["bbox"]["top"])
        w = int(block["bbox"]["width"])
        h = int(block["bbox"]["height"])
        label = str(block.get("category") or "region")
        color = color_map.get(label, (50, 120, 200))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            img,
            label,
            (x, max(0, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(layout_vis_path), img)


def _write_layout_json(
    image_path: Path,
    layout_blocks: List[Dict[str, Any]],
    layout_json_path: Path,
    image_size: Tuple[int, int],
) -> None:
    """Persist layout blocks as a standalone JSON for inspection."""
    ensure_dir(layout_json_path.parent)
    width, height = image_size

    payload = {
        "source_file": str(image_path),
        "layout_model": "cv-contour-v1",
        "image_size": {"width": width, "height": height},
        "blocks": layout_blocks,
    }
    layout_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_ocr_auto(
    image_path: str | Path,
    tsv_output_path: str | Path,
    layout_vis_path: str | Path | None = None,
    layout_json_path: str | Path | None = None,
    prefer_layout: bool = True,
) -> dict:
    """
    Try LayoutParser-based OCR; on failure, fall back to plain Tesseract OCR.
    """
    if prefer_layout:
        try:
            return run_layout_ocr(
                image_path,
                tsv_output_path,
                layout_vis_path=layout_vis_path,
                layout_json_path=layout_json_path,
            )
        except Exception as exc:
            print(f"[warn] LayoutParser unavailable or failed ({exc}); falling back to Tesseract-only OCR.")
    return run_ocr(image_path, tsv_output_path)
