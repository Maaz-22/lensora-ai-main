"""Lensora AI — Milestone 2 interactive Streamlit application for image OCR."""

import hashlib
from pathlib import Path
from typing import Any

import cv2
import streamlit as st

from src.image_processing import decode_image_bytes, draw_bounding_boxes
from src.ocr_engine import extract_text_from_image, get_reader


@st.cache_resource(show_spinner="Loading EasyOCR model...")
def load_ocr_reader():
    """Cache the EasyOCR Reader across Streamlit reruns."""
    return get_reader(["en"])


def _compute_image_hash(image_bytes: bytes) -> str:
    """Return a SHA-256 digest to uniquely identify uploaded image bytes."""
    return hashlib.sha256(image_bytes).hexdigest()


def _render_results(bgr_image, result: dict[str, Any], filename: str) -> None:
    """Display the annotated image, full extracted text, download button, and region details."""
    detections = result["detections"]
    oriented_bgr = result.get("oriented_image", bgr_image)
    prep = result.get("preprocessing", {})

    notes = []
    if prep.get("perspective_applied"):
        notes.append("Perspective corrected")
    if prep.get("deskew_angle"):
        notes.append(f"Deskewed ({prep['deskew_angle']:+.1f}°)")
    if notes:
        st.info("Auto-orientation applied: " + " · ".join(notes))

    col_orig, col_annot = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_annot:
        st.subheader("Detected Text Regions")
        if detections:
            annotated_bgr = draw_bounding_boxes(oriented_bgr, detections)
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            st.info("No bounding boxes to display.")

    st.divider()

    if not detections:
        st.warning("No readable text was detected in this image.")
        return

    st.subheader("Extracted Text")
    full_text = result["full_text"]
    st.text_area("Complete Output", value=full_text, height=180)

    download_name = f"{Path(filename).stem}_extracted.txt"
    st.download_button(
        label="Download Extracted Text (.txt)",
        data=full_text.encode("utf-8"),
        file_name=download_name,
        mime="text/plain",
    )

    st.subheader("Detected Regions & Confidence Scores")
    region_rows = [
        {
            "#": idx,
            "Text": item["text"],
            "Confidence": f"{item['confidence']:.2%}",
            "Bounding Box": str(item["bbox"]),
        }
        for idx, item in enumerate(detections, start=1)
    ]
    st.dataframe(region_rows, use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Lensora AI Streamlit interface."""
    st.set_page_config(page_title="Lensora AI — Image OCR", layout="wide")
    st.title("Lensora AI")
    st.caption("Phase 1 · Milestone 2 — Interactive Image Text Extraction")

    if "last_ocr" not in st.session_state:
        st.session_state["last_ocr"] = None

    uploaded_file = st.file_uploader(
        "Upload an image (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("Upload a JPG, JPEG, or PNG image to begin.")
        return

    image_bytes = uploaded_file.getvalue()
    image_hash = _compute_image_hash(image_bytes)

    try:
        bgr_image = decode_image_bytes(image_bytes)
    except ValueError as exc:
        st.error(f"Invalid image file: {exc}")
        return

    extract_clicked = st.button("Extract Text", type="primary")
    last_ocr = st.session_state["last_ocr"]
    already_cached = last_ocr is not None and last_ocr["hash"] == image_hash

    if extract_clicked and not already_cached:
        try:
            reader = load_ocr_reader()
            with st.spinner("Extracting text from image..."):
                result = extract_text_from_image(
                    bgr_image,
                    source_name=uploaded_file.name,
                    reader=reader,
                )
            st.session_state["last_ocr"] = {"hash": image_hash, "result": result}
            already_cached = True
        except (ValueError, RuntimeError) as exc:
            st.error(f"OCR failed: {exc}")
            return

    if already_cached:
        _render_results(bgr_image, st.session_state["last_ocr"]["result"], uploaded_file.name)
    else:
        st.subheader("Uploaded Image")
        st.image(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), use_container_width=True)


if __name__ == "__main__":
    main()


