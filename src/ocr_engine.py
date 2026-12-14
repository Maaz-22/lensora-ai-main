"""OCR engine module powered by EasyOCR."""

from pathlib import Path
from typing import Any
import cv2
import easyocr
import numpy as np

from src.image_processing import load_image, preprocess_for_ocr

# Module-level singleton so EasyOCR model weights are loaded into memory only once.
_reader: easyocr.Reader | None = None


def get_reader(languages: list[str] | None = None) -> easyocr.Reader:
    """Return a cached EasyOCR Reader instance, initializing it on first use."""
    global _reader
    if _reader is None:
        target_languages = languages or ["en"]
        # Force CPU mode (gpu=False) for consistent execution without CUDA.
        _reader = easyocr.Reader(target_languages, gpu=False)
    return _reader


def _format_bbox(raw_bbox: Any, scale: float = 1.0) -> list[list[int]]:
    """Convert EasyOCR bounding box coordinates to [x, y] integers in original image space."""
    return [[int(round(x / scale)), int(round(y / scale))] for x, y in raw_bbox]


def _sort_detections_reading_order(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort detections top-to-bottom by line and left-to-right within each line."""
    if not detections:
        return detections

    def line_metrics(item: dict[str, Any]) -> tuple[float, float, float]:
        ys = [pt[1] for pt in item["bbox"]]
        xs = [pt[0] for pt in item["bbox"]]
        y_center = (min(ys) + max(ys)) / 2.0
        height = max(1.0, float(max(ys) - min(ys)))
        x_left = float(min(xs))
        return y_center, height, x_left

    # Sort primarily by vertical center, then cluster items on the same horizontal line.
    ordered_by_y = sorted(detections, key=lambda d: line_metrics(d)[0])
    lines: list[list[dict[str, Any]]] = []
    current_line: list[dict[str, Any]] = [ordered_by_y[0]]
    current_y, current_h, _ = line_metrics(ordered_by_y[0])

    for item in ordered_by_y[1:]:
        y_center, height, _ = line_metrics(item)
        tolerance = max(current_h, height) * 0.5
        if abs(y_center - current_y) <= tolerance:
            current_line.append(item)
        else:
            lines.append(sorted(current_line, key=lambda d: line_metrics(d)[2]))
            current_line = [item]
            current_y, current_h = y_center, height

    lines.append(sorted(current_line, key=lambda d: line_metrics(d)[2]))
    return [item for line in lines for item in line]


def extract_text_from_image(
    bgr_image: np.ndarray,
    source_name: str = "image",
    reader: easyocr.Reader | None = None,
    preprocess: bool = True,
) -> dict[str, Any]:
    """Detect and extract text from an in-memory BGR image array."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError(f"Invalid or empty image data for '{source_name}'.")

    if preprocess:
        processed_bgr, prep_meta = preprocess_for_ocr(bgr_image)
        scale = float(prep_meta["scale"])
        oriented_bgr = prep_meta["oriented_image"]
    else:
        processed_bgr = bgr_image
        scale = 1.0
        oriented_bgr = bgr_image
        prep_meta = {"perspective_applied": False, "deskew_angle": 0.0, "clahe_applied": False}

    rgb_image = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

    try:
        active_reader = reader or get_reader(["en"])
        # Use canvas_size=3200 so upscaled images are not downscaled by EasyOCR's 2560 default.
        # Keep paragraph=False so per-region confidence scores are preserved.
        raw_results = active_reader.readtext(
            rgb_image,
            canvas_size=3200,
            mag_ratio=1.0,
            paragraph=False,
        )
    except Exception as exc:
        raise RuntimeError(f"OCR processing failed for '{source_name}': {exc}") from exc

    detections: list[dict[str, Any]] = []

    for raw_bbox, text, confidence in raw_results:
        cleaned_text = text.strip()
        if not cleaned_text:
            continue

        detections.append(
            {
                "text": cleaned_text,
                "confidence": float(confidence),
                "bbox": _format_bbox(raw_bbox, scale=scale),
            }
        )

    detections = _sort_detections_reading_order(detections)
    text_lines = [item["text"] for item in detections]

    return {
        "image_path": source_name,
        "full_text": "\n".join(text_lines),
        "detections": detections,
        "oriented_image": oriented_bgr,
        "preprocessing": {
            "scale": scale,
            "perspective_applied": prep_meta["perspective_applied"],
            "deskew_angle": prep_meta["deskew_angle"],
            "clahe_applied": prep_meta["clahe_applied"],
        },
    }


def extract_text(image_path: str | Path) -> dict[str, Any]:
    """Detect and extract text from an image file.

    Args:
        image_path: Path to the input image file.

    Returns:
        Dictionary containing:
            - image_path: Resolved input image path string.
            - full_text: Combined extracted text lines.
            - detections: List of dicts with 'text', 'confidence', and 'bbox'.
    """
    # Validate and load the image first so invalid paths fail fast before OCR runs.
    bgr_image = load_image(image_path)
    return extract_text_from_image(bgr_image, source_name=str(image_path))
