from __future__ import annotations

from pathlib import Path
import os
from typing import List, Dict, Any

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
