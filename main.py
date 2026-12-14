"""Lensora AI — Milestone 1 CLI entry point for basic image text extraction."""

import argparse
import sys
from pathlib import Path

from src.ocr_engine import extract_text

DEFAULT_SAMPLE_IMAGE = Path("samples/sample_text.png")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the OCR CLI."""
    parser = argparse.ArgumentParser(
        description="Lensora AI: Extract text, confidence scores, and bounding boxes from an image."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=str(DEFAULT_SAMPLE_IMAGE),
        help=f"Path to the input image (default: {DEFAULT_SAMPLE_IMAGE})",
    )
    return parser.parse_args()


def print_results(result: dict) -> None:
    """Display extracted text, confidence scores, and bounding box coordinates."""
    detections = result["detections"]

    print(f"\nImage: {result['image_path']}")
    print("-" * 50)

    if not detections:
        print("No text detected.")
        return

    print("Extracted Text:")
    print(result["full_text"])
    print("\nDetected Regions:")
    for idx, item in enumerate(detections, start=1):
        print(
            f"  [{idx}] Text: {item['text']!r} | "
            f"Confidence: {item['confidence']:.4f} | "
            f"BBox: {item['bbox']}"
        )


def main() -> int:
    """Run basic OCR on the provided image path."""
    args = parse_args()

    try:
        result = extract_text(args.image_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_results(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
