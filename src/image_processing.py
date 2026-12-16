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


def downscale_if_oversized(
    bgr_image: np.ndarray,
    max_long_side: int = 1800,
) -> np.ndarray:
    """Downscale very large photos so CPU OCR stays fast and memory-safe."""
    height, width = bgr_image.shape[:2]
    long_side = max(height, width)
    if long_side <= max_long_side:
        return bgr_image

    scale = max_long_side / long_side
    new_size = (int(round(width * scale)), int(round(height * scale)))
    return cv2.resize(bgr_image, new_size, interpolation=cv2.INTER_AREA)


def upscale_if_small(
    bgr_image: np.ndarray,
    max_long_side: int = 1800,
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


def compute_sharpness_score(
    bgr_image: np.ndarray,
    blur_threshold: float = 250.0,
) -> tuple[float, bool]:
    """Return resolution-normalized Laplacian variance and whether the image is blurry."""
    orig_h, orig_w = bgr_image.shape[:2]
    max_dim = max(orig_h, orig_w)
    scale = 800.0 / max_dim if max_dim > 800 else 1.0
    small = (
        cv2.resize(bgr_image, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr_image
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    return score, score < blur_threshold


def sharpen_if_blurry(
    bgr_image: np.ndarray,
    sharpness_score: float,
    sharpen_threshold: float = 120.0,
    amount: float = 0.8,
) -> tuple[np.ndarray, bool]:
    """Apply a gentle unsharp mask only for genuinely soft/out-of-focus images.

    Grainy images with moderate sharpness (e.g. 120-250) are left unsharpened so
    noise is not amplified, while still being flagged as blurry for video selection.
    """
    if sharpness_score >= sharpen_threshold:
        return bgr_image, False

    blurred = cv2.GaussianBlur(bgr_image, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(bgr_image, 1.0 + amount, blurred, -amount, 0)
    return sharpened, True


def normalize_uneven_lighting(
    bgr_image: np.ndarray,
    bg_spread_threshold: float = 55.0,
) -> tuple[np.ndarray, bool]:
    """Even out harsh shadows on light-background documents without touching dark UIs."""
    orig_h, orig_w = bgr_image.shape[:2]
    max_dim = max(orig_h, orig_w)
    scale = 600.0 / max_dim if max_dim > 600 else 1.0
    small = (
        cv2.resize(bgr_image, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr_image
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Leave dark-background / dark-mode images untouched.
    if float(np.median(gray)) < 100.0:
        return bgr_image, False

    bg_est = cv2.medianBlur(gray, 51)
    spread = float(np.percentile(bg_est, 90) - np.percentile(bg_est, 10))
    if spread < bg_spread_threshold:
        return bgr_image, False

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    k = max(31, (min(l_channel.shape[:2]) // 6) | 1)
    k = min(k, 81)
    bg_l = cv2.medianBlur(l_channel, k)
    norm_l = np.clip(
        (l_channel.astype(np.float32) / np.maximum(bg_l.astype(np.float32), 1.0)) * 235.0,
        0,
        255,
    ).astype(np.uint8)
    normalized_bgr = cv2.cvtColor(cv2.merge((norm_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    return normalized_bgr, True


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


def estimate_skew_angle(
    bgr_image: np.ndarray,
    min_angle: float = 1.0,
    max_angle: float = 45.0,
) -> float:
    """Estimate dominant text-line skew angle in degrees within [-45, +45].

    Returns 0.0 when text is already upright or orientation is ambiguous.
    """
    orig_h, orig_w = bgr_image.shape[:2]
    max_dim = max(orig_h, orig_w)
    scale = 1000.0 / max_dim if max_dim > 1000 else 1.0
    small = (
        cv2.resize(bgr_image, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr_image
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # If background is dark and text is light, flip so foreground text is white.
    if np.mean(binary > 0) > 0.5:
        binary = cv2.bitwise_not(binary)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    connected = cv2.dilate(binary, kernel, iterations=1)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: list[float] = []
    for contour in contours:
        if cv2.contourArea(contour) < 80:
            continue
        (_, (w, h), raw_angle) = cv2.minAreaRect(contour)
        if min(w, h) <= 0:
            continue
        if max(w, h) / min(w, h) < 1.8:
            continue

        # Normalize OpenCV minAreaRect angle to text-line tilt in [-45, 45].
        angle = raw_angle + 90.0 if w < h else raw_angle
        while angle < -45.0:
            angle += 90.0
        while angle > 45.0:
            angle -= 90.0

        if abs(angle) <= max_angle:
            angles.append(float(angle))

    if len(angles) < 3:
        return 0.0

    median_angle = float(np.median(angles))
    mad = float(np.median(np.abs(np.array(angles) - median_angle)))
    # Skip rotation if lines disagree strongly (e.g., multi-angle graphic art) or tilt is tiny.
    if mad > 6.0 or abs(median_angle) < min_angle:
        return 0.0

    return round(median_angle, 2)


def rotate_image_bound(bgr_image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by -angle degrees around its center without clipping corners."""
    if abs(angle) < 0.01:
        return bgr_image

    h, w = bgr_image.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    # OpenCV positive angle rotates counter-clockwise; negate skew angle to deskew.
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])

    new_w = int(round((h * sin_val) + (w * cos_val)))
    new_h = int(round((h * cos_val) + (w * sin_val)))

    matrix[0, 2] += (new_w / 2.0) - cx
    matrix[1, 2] += (new_h / 2.0) - cy

    return cv2.warpAffine(
        bgr_image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def correct_orientation(
    bgr_image: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply skew correction without cropping any region of the image."""
    skew_angle = estimate_skew_angle(bgr_image)
    working = rotate_image_bound(bgr_image, skew_angle) if skew_angle != 0.0 else bgr_image
    return working, {"deskew_angle": skew_angle}


def preprocess_for_ocr(
    bgr_image: np.ndarray,
    include_printed_enhancements: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run selective preprocessing (downscale, deskew, blur/lighting check, upscale, CLAHE)."""
    bounded = downscale_if_oversized(bgr_image, max_long_side=1800)
    oriented, orient_meta = correct_orientation(bounded)
    sharpness_score, is_blurry = compute_sharpness_score(oriented)

    if not include_printed_enhancements:
        return oriented, {
            "oriented_image": oriented,
            "scale": 1.0,
            "sharpness_score": sharpness_score,
            "is_blurry": is_blurry,
            "sharpened": False,
            "lighting_normalized": False,
            "clahe_applied": False,
            **orient_meta,
        }

    lit, lighting_normalized = normalize_uneven_lighting(oriented)
    upscaled, scale = upscale_if_small(lit, max_long_side=1280)
    sharpened_img, sharpened = sharpen_if_blurry(upscaled, sharpness_score=sharpness_score)
    processed, clahe_applied = enhance_low_contrast(sharpened_img)
    return processed, {
        "oriented_image": oriented,
        "scale": scale,
        "sharpness_score": sharpness_score,
        "is_blurry": is_blurry,
        "sharpened": sharpened,
        "lighting_normalized": lighting_normalized,
        "clahe_applied": clahe_applied,
        **orient_meta,
    }
