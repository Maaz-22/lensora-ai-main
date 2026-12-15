"""Lensora AI — Interactive Streamlit application for printed and handwritten OCR."""

import hashlib
from pathlib import Path
from typing import Any

import cv2
import streamlit as st

from src.image_processing import decode_image_bytes, draw_bounding_boxes
from src.ocr_engine import extract_text_from_image, get_reader

MODE_OPTIONS = {
    "Printed (Local EasyOCR)": "printed",
    "Handwritten (OpenRouter Vision AI)": "handwritten",
}


@st.cache_resource(show_spinner="Loading EasyOCR model...")
def load_ocr_reader():
    """Cache the EasyOCR Reader across Streamlit reruns."""
    return get_reader(["en"])


def _compute_image_hash(image_bytes: bytes) -> str:
    """Return a SHA-256 digest to uniquely identify uploaded image bytes."""
    return hashlib.sha256(image_bytes).hexdigest()


def _render_results(bgr_image, result: dict[str, Any], filename: str) -> None:
    """Display the annotated/oriented image, extracted text, download button, and details."""
    detections = result["detections"]
    oriented_bgr = result.get("oriented_image", bgr_image)
    prep = result.get("preprocessing", {})
    mode = result.get("mode", "printed")
    model_used = result.get("model_used", "easyocr")

    notes = []
    if prep.get("deskew_angle"):
        notes.append(f"Deskewed ({prep['deskew_angle']:+.1f}°)")
    if prep.get("lighting_normalized"):
        notes.append("Shadow/lighting normalized")
    if prep.get("sharpened"):
        notes.append("Mild sharpening")
    if prep.get("clahe_applied"):
        notes.append("Contrast enhanced")
    if notes:
        st.info("Preprocessing applied: " + " · ".join(notes))

    if prep.get("is_blurry"):
        st.warning(
            f"Image appears blurry (sharpness score: {prep.get('sharpness_score')}); "
            "OCR accuracy may be reduced."
        )

    if mode == "handwritten":
        st.caption(f"Handwriting model used: `{model_used}`")

    col_orig, col_annot = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_annot:
        boxed_detections = [d for d in detections if d.get("bbox") is not None]
        if boxed_detections:
            st.subheader("Detected Text Regions")
            annotated_bgr = draw_bounding_boxes(oriented_bgr, boxed_detections)
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            st.subheader("Processed Image")
            st.image(cv2.cvtColor(oriented_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.divider()

    if not result["full_text"]:
        st.warning("No readable text was detected in this image.")
        return

    st.subheader("Extracted Text")
    full_text = result["full_text"]
    st.text_area("Complete Output", value=full_text, height=200)

    download_name = f"{Path(filename).stem}_extracted.txt"
    st.download_button(
        label="Download Extracted Text (.txt)",
        data=full_text.encode("utf-8"),
        file_name=download_name,
        mime="text/plain",
    )

    if boxed_detections:
        st.subheader("Detected Regions & Confidence Scores")
        region_rows = [
            {
                "#": idx,
                "Text": item["text"],
                "Confidence": f"{item['confidence']:.2%}",
                "Bounding Box": str(item["bbox"]),
            }
            for idx, item in enumerate(boxed_detections, start=1)
        ]
        st.dataframe(region_rows, use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Lensora AI Streamlit interface."""
    st.set_page_config(page_title="Lensora AI — Image OCR", layout="wide")
    st.title("Lensora AI")
    st.caption("Local EasyOCR for printed text · OpenRouter Vision AI for handwriting")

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

    mode_label = st.radio(
        "Recognition Mode",
        options=list(MODE_OPTIONS.keys()),
        horizontal=True,
    )
    ocr_mode = MODE_OPTIONS[mode_label]

    extract_clicked = st.button("Extract Text", type="primary")
    last_ocr = st.session_state["last_ocr"]
    already_cached = (
        last_ocr is not None
        and last_ocr["hash"] == image_hash
        and last_ocr["mode"] == ocr_mode
    )

    if extract_clicked and not already_cached:
        try:
            reader = load_ocr_reader() if ocr_mode == "printed" else None
            spinner_msg = (
                "Transcribing handwriting via OpenRouter..."
                if ocr_mode == "handwritten"
                else "Extracting text from image..."
            )
            with st.spinner(spinner_msg):
                result = extract_text_from_image(
                    bgr_image,
                    source_name=uploaded_file.name,
                    reader=reader,
                    mode=ocr_mode,
                )
            st.session_state["last_ocr"] = {
                "hash": image_hash,
                "mode": ocr_mode,
                "result": result,
            }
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
