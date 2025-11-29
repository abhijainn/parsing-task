from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

from .utils import ensure_dir


def preprocess_image(input_path: str | Path, output_path: str | Path) -> dict:
    """
    Light preprocessing: grayscale, denoise, adaptive threshold, deskew.
    Saves the deskewed binary image to output_path.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    image = cv2.imread(str(input_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image at {input_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )

    angle = compute_skew_angle(binary)
    rotated = rotate_image(binary, angle)

    cv2.imwrite(str(output_path), rotated)

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "original_shape": image.shape[:2],
        "deskew_angle_degrees": float(angle),
        "steps": [
            "grayscale",
            "median_blur",
            "adaptive_threshold",
            "deskew",
        ],
    }


def compute_skew_angle(binary_image: np.ndarray) -> float:
    """Estimate skew angle using minAreaRect on foreground pixels."""
    coords = cv2.findNonZero(255 - binary_image)
    if coords is None or len(coords) < 50:
        return 0.0

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = 90 + angle
    return angle


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image around its center with a white background."""
    if abs(angle) < 0.5:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return rotated
