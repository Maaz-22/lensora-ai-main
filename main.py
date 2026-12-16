"""Lensora AI — CLI entry point for image and video text extraction."""

import argparse
import sys
from pathlib import Path

from src.ocr_engine import VALID_OCR_MODES, extract_text
from src.video_ocr import SUPPORTED_VIDEO_EXTENSIONS, extract_text_from_video_path

DEFAULT_SAMPLE_IMAGE = Path("samples/sample_text.png")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the OCR CLI."""
    parser = argparse.ArgumentParser(
        description="Lensora AI: Extract text from an image or video file."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=str(DEFAULT_SAMPLE_IMAGE),
        help=f"Path to the input image or video (default: {DEFAULT_SAMPLE_IMAGE})",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_OCR_MODES,
        default="printed",
        help="Recognition mode: printed (EasyOCR), handwritten (OpenRouter), or glm (GLM-OCR API).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Video sampling interval in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of video frames to sample.",
    )
    return parser.parse_args()


def print_image_results(result: dict) -> None:
    """Display extracted text, confidence scores, and bounding box coordinates for images."""
    detections = result["detections"]

    print(
        f"\nImage: {result['image_path']} "
        f"(mode={result.get('mode', 'printed')}, model={result.get('model_used', 'easyocr')})"
    )
    print("-" * 50)

    if not detections:
        print("No text detected.")
        return

    print("Extracted Text:")
    print(result["full_text"])
    print("\nDetected Regions:")
    for idx, item in enumerate(detections, start=1):
        source = item.get("source", "printed")
        conf = item["confidence"]
        conf_str = f"{conf:.4f}" if conf is not None else "N/A"
        bbox_str = str(item["bbox"]) if item.get("bbox") is not None else "Full Image"
        print(
            f"  [{idx}] Text: {item['text']!r} | "
            f"Type: {source} | "
            f"Confidence: {conf_str} | "
            f"BBox: {bbox_str}"
        )


def print_video_results(result: dict) -> None:
    """Display video metadata and timestamped extracted text."""
    meta = result["video_meta"]
    print(
        f"\nVideo: {result['video_path']} "
        f"(mode={result['mode']}, duration={meta['duration_label']}, "
        f"fps={meta['fps']}, sampled={meta['sampled_frames']}, ocr_calls={meta['ocr_processed_frames']})"
    )
    print("-" * 50)

    if not result["timeline"]:
        print("No text detected across sampled frames.")
        return

    print("Timestamped Extracted Text:")
    print(result["full_text"])


def main() -> int:
    """Run OCR on the provided image or video path."""
    args = parse_args()
    input_path = Path(args.input_path)

    try:
        if input_path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            result = extract_text_from_video_path(
                input_path,
                mode=args.mode,
                sample_interval_sec=args.interval,
                max_frames=args.max_frames,
            )
            print_video_results(result)
        else:
            result = extract_text(input_path, mode=args.mode)
            print_image_results(result)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
