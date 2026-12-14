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


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(sums)]
    rect[2] = pts[np.argmax(sums)]
    rect[1] = pts[np.argmin(diffs)]
    rect[3] = pts[np.argmax(diffs)]
    return rect


def detect_document_quad(
    bgr_image: np.ndarray,
    min_area_ratio: float = 0.20,
    max_area_ratio: float = 0.95,
) -> np.ndarray | None:
    """Detect a dominant 4-corner document contour if clearly present."""
    orig_h, orig_w = bgr_image.shape[:2]
    max_dim = max(orig_h, orig_w)
    scale = 800.0 / max_dim if max_dim > 800 else 1.0
    small = (
        cv2.resize(bgr_image, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr_image
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    small_area = float(small.shape[0] * small.shape[1])
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < min_area_ratio * small_area or area > max_area_ratio * small_area:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32) / scale
            return order_quad_points(pts)

    return None


def four_point_transform(bgr_image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Apply perspective warp to flatten a 4-corner document region."""
    tl, tr, br, bl = order_quad_points(quad)

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(1, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(1, int(round(max(height_right, height_left))))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    return cv2.warpPerspective(bgr_image, matrix, (max_width, max_height), flags=cv2.INTER_CUBIC)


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


def correct_orientation_and_perspective(
    bgr_image: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply perspective unwarping (when a document quad exists) and skew correction."""
    working = bgr_image
    perspective_applied = False

    quad = detect_document_quad(working)
    if quad is not None:
        working = four_point_transform(working, quad)
        perspective_applied = True

    skew_angle = estimate_skew_angle(working)
    if skew_angle != 0.0:
        working = rotate_image_bound(working, skew_angle)

    return working, {
        "perspective_applied": perspective_applied,
        "deskew_angle": skew_angle,
    }


def preprocess_for_ocr(bgr_image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Run selective preprocessing (downscale oversized + perspective/deskew + upscale + CLAHE)."""
    bounded = downscale_if_oversized(bgr_image, max_long_side=1800)
    oriented, orient_meta = correct_orientation_and_perspective(bounded)
    upscaled, scale = upscale_if_small(oriented, max_long_side=1800)
    processed, clahe_applied = enhance_low_contrast(upscaled)
    return processed, {
        "oriented_image": oriented,
        "scale": scale,
        "clahe_applied": clahe_applied,
        **orient_meta,
    }
