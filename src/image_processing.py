"""Basic image loading, validation, and annotation utilities using OpenCV."""

from pathlib import Path
from typing import Any
import cv2
import numpy as np


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def validate_image_path(image_path: str | Path) -> Path:
    """Validate that the given path exists, is a file, and has a supported extension."""
    if not image_path or not str(image_path).strip():
        raise ValueError("Image path cannot be empty.")

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}"
        )

    return path


def load_image(image_path: str | Path) -> np.ndarray:
    """Load and validate an image from disk using OpenCV.

    Returns the image as a BGR NumPy array.
    """
    path = validate_image_path(image_path)

    # OpenCV reads images in BGR color order; None indicates a corrupt or unreadable file.
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise ValueError(f"Failed to decode image file (corrupt or invalid image): {path}")

    return image


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into a validated BGR NumPy array."""
    if not image_bytes:
        raise ValueError("Uploaded file is empty.")

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Failed to decode uploaded image (corrupt or unsupported file).")

    return image


def draw_bounding_boxes(
    bgr_image: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw bounding boxes and region indices around detected text regions."""
    annotated = bgr_image.copy()

    for idx, item in enumerate(detections, start=1):
        points = np.array(item["bbox"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [points], isClosed=True, color=(0, 200, 0), thickness=2)

        # Place region index slightly above the top-left corner when space permits.
        top_left_x, top_left_y = item["bbox"][0]
        label_y = max(top_left_y - 6, 16)
        cv2.putText(
            annotated,
            str(idx),
            (top_left_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def upscale_if_small(
    bgr_image: np.ndarray,
    max_long_side: int = 2200,
) -> tuple[np.ndarray, float]:
    """Upscale small/medium images with bicubic interpolation to improve small-text OCR.

    Returns (processed_image, scale_factor).
    """
    height, width = bgr_image.shape[:2]
    long_side = max(height, width)

    if long_side < 1000:
        scale = 2.0
    elif long_side < 1500:
        scale = 1.5
    else:
        return bgr_image, 1.0

    # Cap upscaled dimensions so large images do not cause excessive CPU latency.
    if long_side * scale > max_long_side:
        scale = max_long_side / long_side

    if scale <= 1.05:
        return bgr_image, 1.0

    new_size = (int(round(width * scale)), int(round(height * scale)))
    upscaled = cv2.resize(bgr_image, new_size, interpolation=cv2.INTER_CUBIC)
    return upscaled, scale


def enhance_low_contrast(
    bgr_image: np.ndarray,
    contrast_std_threshold: float = 35.0,
) -> tuple[np.ndarray, bool]:
    """Apply CLAHE on luminance only when the image has genuinely low contrast."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) >= contrast_std_threshold:
        return bgr_image, False

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced_bgr = cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    return enhanced_bgr, True


def preprocess_for_ocr(bgr_image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Run selective preprocessing (adaptive upscaling + conditional CLAHE) for OCR."""
    upscaled, scale = upscale_if_small(bgr_image)
    processed, clahe_applied = enhance_low_contrast(upscaled)
    return processed, {"scale": scale, "clahe_applied": clahe_applied}
