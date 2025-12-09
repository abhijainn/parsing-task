from __future__ import annotations

import re
import statistics
from typing import List, Dict, Any, Tuple, Optional


KEYWORDS_SECTION = [
    "ORDINANCE",
    "SECTION",
    "BE IT ORDAINED",
]
KEYWORDS_PENALTY = [
    "PENALTY",
    "FINE",
    "IMPRISONMENT",
    "MISDEMEANOR",
    "$",
]


def build_blocks(
    rows: List[Dict[str, Any]],
    image_size: Tuple[int, int],
    layout_blocks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Group OCR rows into block-level records, enriched with layout detection."""
    layout_map = {b["block_num"]: b for b in (layout_blocks or []) if "block_num" in b}
    block_store: Dict[int, Dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        if row["level"] != 5:  # only words
            continue
        text = (row.get("text") or "").strip()
        if not text:
            continue

        block_num = row["block_num"]
        block = block_store.setdefault(
            block_num,
            {
                "block_num": block_num,
                "words": [],
                "lefts": [],
                "rights": [],
                "tops": [],
                "bottoms": [],
                "heights": [],
                "confs": [],
                "lines": {},
            },
        )

        block["words"].append((row["line_num"], idx, text))
        block["lefts"].append(row["left"])
        block["tops"].append(row["top"])
        block["rights"].append(row["left"] + row["width"])
        block["bottoms"].append(row["top"] + row["height"])
        block["heights"].append(row["height"])
        if row["conf"] is not None:
            block["confs"].append(row["conf"])
        block["lines"].setdefault(row["line_num"], []).append(text)
        if row.get("layout_category") and "layout_meta" not in block:
            block["layout_meta"] = {
                "category": row.get("layout_category"),
                "score": row.get("layout_score"),
            }

    blocks: List[Dict[str, Any]] = []
    for block_num, data in sorted(block_store.items()):
        sorted_words = sorted(data["words"], key=lambda x: (x[0], x[1]))
        text = " ".join(word for _, __, word in sorted_words)
        avg_height = statistics.mean(data["heights"]) if data["heights"] else 0.0
        avg_conf = statistics.mean(data["confs"]) if data["confs"] else None
        left = min(data["lefts"]) if data["lefts"] else 0
        right = max(data["rights"]) if data["rights"] else 0
        top = min(data["tops"]) if data["tops"] else 0
        bottom = max(data["bottoms"]) if data["bottoms"] else 0
        layout_meta = data.get("layout_meta") or layout_map.get(block_num, {})
        blocks.append(
            {
                "id": f"block-{block_num}",
                "block_num": block_num,
                "text": text,
                "bbox": {
                    "left": left,
                    "top": top,
                    "width": right - left,
                    "height": bottom - top,
                },
                "layout_category": layout_meta.get("category"),
                "layout_score": layout_meta.get("score"),
                "avg_char_height": avg_height,
                "ocr_confidence": avg_conf,
                "column": 0,
                "role": "text",
                "role_confidence": 0.4,
                "reading_order": 0,
            }
        )

    infer_columns(blocks, image_size[0])
    assign_roles(blocks)
    assign_reading_order(blocks)
    return blocks


def infer_columns(blocks: List[Dict[str, Any]], page_width: int) -> None:
    """Assign column ids based on x-centers; single- or two-column heuristic."""
    if not blocks or page_width <= 0:
        return
    centers = sorted((b["bbox"]["left"] + b["bbox"]["width"] / 2 for b in blocks))
    if len(centers) < 2:
        return
    diffs = [b - a for a, b in zip(centers, centers[1:])]
    if not diffs:
        return
    max_gap = max(diffs)
    boundary = None
    if max_gap > page_width * 0.1:
        gap_index = diffs.index(max_gap)
        boundary = (centers[gap_index] + centers[gap_index + 1]) / 2
    if boundary is None:
        for b in blocks:
            b["column"] = 0
        return
    for b in blocks:
        center = b["bbox"]["left"] + b["bbox"]["width"] / 2
        b["column"] = 0 if center <= boundary else 1


def assign_roles(blocks: List[Dict[str, Any]]) -> None:
    """Label blocks using simple heuristics."""
    if not blocks:
        return
    heights = [b["avg_char_height"] for b in blocks if b["avg_char_height"]]
    median_height = statistics.median(heights) if heights else 0

    for b in blocks:
        text_upper = b["text"].upper()
        uppercase_ratio = (
            sum(c.isupper() for c in b["text"] if c.isalpha())
            / max(1, sum(c.isalpha() for c in b["text"]))
        )
        layout_category = (b.get("layout_category") or "").lower()
        role = "text"
        role_conf = 0.4

        # Seed roles from layout detection when available.
        layout_to_role = {
            "title": ("title", 0.8),
            "text": ("text", 0.5),
            "list": ("section", 0.6),
            "table": ("table", 0.8),
            "figure": ("figure", 0.8),
        }
        if layout_category in layout_to_role:
            role, role_conf = layout_to_role[layout_category]

        if any(k in text_upper for k in KEYWORDS_PENALTY):
            role = "penalty"
            role_conf = 0.75
        elif any(k in text_upper for k in KEYWORDS_SECTION):
            role = "section"
            role_conf = 0.65
        elif uppercase_ratio > 0.6 and b["avg_char_height"] >= median_height * 1.2:
            role = "title"
            role_conf = 0.7

        b["role"] = role
        b["role_confidence"] = role_conf


def assign_reading_order(blocks: List[Dict[str, Any]]) -> None:
    """Assign reading order roughly top-to-bottom then left-to-right by column."""
    ordered = sorted(
        blocks,
        key=lambda b: (b.get("column", 0), b["bbox"]["top"], b["bbox"]["left"]),
    )
    for idx, b in enumerate(ordered):
        b["reading_order"] = idx


def derive_ordinances(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract coarse ordinance summary objects."""
    if not blocks:
        return []

    title = next(
        (b["text"] for b in blocks if b["role"] == "title" and len(b["text"]) > 5),
        None,
    )
    if title is None:
        for b in blocks:
            if "ORDINANCE" in b["text"].upper():
                title = b["text"]
                break

    sections = [b["text"] for b in blocks if b["role"] == "section"]
    penalties = [b["text"] for b in blocks if b["role"] == "penalty"]

    return [
        {
            "title": title,
            "sections": sections,
            "penalties": penalties,
            "scope": infer_scope(sections),
            "confidence": 0.5
            + 0.1 * int(bool(title))
            + 0.1 * int(bool(sections))
            + 0.1 * int(bool(penalties)),
        }
    ]


def infer_scope(sections: List[str]) -> str | None:
    """Light heuristic to derive scope."""
    if not sections:
        return None
    joined = " ".join(sections)
    match = re.search(r"SECTION\s+\d+\.?\s*(.*?)(?=SECTION|$)", joined, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
        return text[:300] if text else None
    return None
