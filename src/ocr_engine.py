"""OCR engine module powered by EasyOCR (printed), OpenRouter (handwriting), and GLM-OCR."""

from pathlib import Path
from typing import Any

import cv2
import easyocr
import numpy as np

from src.glm_ocr import extract_text_glm
from src.handwriting_ocr import extract_handwriting_openrouter
from src.image_processing import load_image, preprocess_for_ocr

VALID_OCR_MODES = ("printed", "handwritten", "glm")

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
    mode: str = "printed",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Detect and extract printed (EasyOCR) or handwritten (OpenRouter) text."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError(f"Invalid or empty image data for '{source_name}'.")
    if mode not in VALID_OCR_MODES:
        raise ValueError(f"Unsupported OCR mode '{mode}'. Choose from: {', '.join(VALID_OCR_MODES)}")

    if preprocess:
        processed_bgr, prep_meta = preprocess_for_ocr(
            bgr_image,
            include_printed_enhancements=(mode == "printed"),
        )
        scale = float(prep_meta["scale"])
        oriented_bgr = prep_meta["oriented_image"]
    else:
        processed_bgr = bgr_image
        scale = 1.0
        oriented_bgr = bgr_image
        prep_meta = {
            "deskew_angle": 0.0,
            "sharpness_score": None,
            "is_blurry": False,
            "sharpened": False,
            "lighting_normalized": False,
            "clahe_applied": False,
        }

    detections: list[dict[str, Any]] = []
    model_used = "easyocr"

    if mode in ("handwritten", "glm"):
        # Send the straightened/oriented image directly to the vision API model.
        api_result = (
            extract_text_glm(oriented_bgr, api_key=api_key)
            if mode == "glm"
            else extract_handwriting_openrouter(oriented_bgr, api_key=api_key)
        )
        model_used = api_result["model_used"]
        full_text = api_result["text"]
        for line in full_text.splitlines():
            cleaned = line.strip()
            if cleaned:
                detections.append(
                    {
                        "text": cleaned,
                        "confidence": None,
                        "bbox": None,
                        "source": mode,
                    }
                )
    else:
        rgb_image = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
        try:
            active_reader = reader or get_reader(["en"])
            raw_results = active_reader.readtext(
                rgb_image,
                canvas_size=1280,
                mag_ratio=1.0,
                paragraph=False,
            )
        except Exception as exc:
            raise RuntimeError(f"OCR processing failed for '{source_name}': {exc}") from exc

        for raw_bbox, text, confidence in raw_results:
            cleaned_text = text.strip()
            if not cleaned_text:
                continue
            detections.append(
                {
                    "text": cleaned_text,
                    "confidence": float(confidence),
                    "bbox": _format_bbox(raw_bbox, scale=scale),
                    "source": "printed",
                }
            )

        detections = _sort_detections_reading_order(detections)
        full_text = "\n".join(item["text"] for item in detections)

    return {
        "image_path": source_name,
        "mode": mode,
        "model_used": model_used,
        "full_text": full_text,
        "detections": detections,
        "oriented_image": oriented_bgr,
        "preprocessing": {
            "scale": scale,
            "deskew_angle": prep_meta["deskew_angle"],
            "sharpness_score": prep_meta["sharpness_score"],
            "is_blurry": prep_meta["is_blurry"],
            "sharpened": prep_meta["sharpened"],
            "lighting_normalized": prep_meta["lighting_normalized"],
            "clahe_applied": prep_meta["clahe_applied"],
        },
    }


def extract_text(image_path: str | Path, mode: str = "printed") -> dict[str, Any]:
    """Detect and extract text from an image file.

    Args:
        image_path: Path to the input image file.
        mode: OCR mode ('printed' for local EasyOCR, 'handwritten' for OpenRouter Vision).
    """
    bgr_image = load_image(image_path)
    return extract_text_from_image(bgr_image, source_name=str(image_path), mode=mode)
