"""Lensora AI — Interactive Streamlit application for image and video OCR."""

import hashlib
from pathlib import Path
from typing import Any

import cv2
import streamlit as st

from src.image_processing import SUPPORTED_IMAGE_EXTENSIONS, decode_image_bytes, draw_bounding_boxes
from src.ocr_engine import extract_text_from_image, get_reader
from src.video_ocr import SUPPORTED_VIDEO_EXTENSIONS, extract_text_from_video_bytes, format_timestamp

MODE_OPTIONS = {
    "Printed (Local EasyOCR)": "printed",
    "Handwritten (OpenRouter Vision AI)": "handwritten",
    "GLM-OCR (glm-ocr.com API)": "glm",
}

IMAGE_UPLOAD_TYPES = [ext.lstrip(".") for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS)]
VIDEO_UPLOAD_TYPES = [ext.lstrip(".") for ext in sorted(SUPPORTED_VIDEO_EXTENSIONS)]


@st.cache_resource(show_spinner="Loading EasyOCR model...")
def load_ocr_reader():
    """Cache the EasyOCR Reader across Streamlit reruns."""
    return get_reader(["en"])


def _compute_bytes_hash(raw_bytes: bytes) -> str:
    """Return a SHA-256 digest to uniquely identify uploaded file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def _render_image_results(bgr_image, result: dict[str, Any], filename: str) -> None:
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

    if mode in ("handwritten", "glm"):
        st.caption(f"Vision model used: `{model_used}`")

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


def _render_video_results(result: dict[str, Any], filename: str) -> None:
    """Display video OCR metrics, timestamped transcript, downloads, and keyframe previews."""
    meta = result["video_meta"]
    timeline = result["timeline"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Duration", meta["duration_label"])
    m2.metric("FPS", f"{meta['fps']:.1f}")
    m3.metric("Frames Sampled", meta["sampled_frames"])
    m4.metric("OCR Calls", meta["ocr_processed_frames"])
    m5.metric("Text Segments", len(timeline))

    if meta["skipped_similar_frames"] > 0:
        st.caption(
            f"Skipped {meta['skipped_similar_frames']} visually similar frame(s) to speed up extraction."
        )

    st.divider()

    if not timeline:
        st.warning("No readable text was detected in the sampled video frames.")
        return

    st.subheader("Timestamped Extracted Text")
    st.text_area("Video Transcript", value=result["full_text"], height=240)

    stem = Path(filename).stem
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Timestamped Text (.txt)",
            data=result["full_text"].encode("utf-8"),
            file_name=f"{stem}_video_ocr.txt",
            mime="text/plain",
        )
    with dl_col2:
        st.download_button(
            label="Download Subtitles (.srt)",
            data=result["srt_text"].encode("utf-8"),
            file_name=f"{stem}_subtitles.srt",
            mime="application/x-subrip",
        )

    st.subheader("Timestamped Segments & Keyframe Previews")
    for idx, entry in enumerate(timeline, start=1):
        start_label = entry["timestamp_label"]
        end_label = format_timestamp(entry["end_timestamp_sec"])
        span_label = start_label if end_label == start_label else f"{start_label} - {end_label}"
        preview_snippet = entry["text"].splitlines()[0][:60]
        with st.expander(f"[{idx}] {span_label} — {preview_snippet}"):
            col_frame, col_text = st.columns([1, 1])
            with col_frame:
                annotated_frame = entry.get("annotated_frame")
                if annotated_frame is not None:
                    st.image(
                        cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        caption=f"Frame #{entry['frame_index']} ({start_label})",
                        use_container_width=True,
                    )
            with col_text:
                st.caption(f"Model: `{entry.get('model_used', result['mode'])}`")
                st.text_area(
                    "Segment Text",
                    value=entry["text"],
                    height=140,
                    key=f"video_seg_{idx}_{entry['frame_index']}",
                )


def _run_image_ocr_ui() -> None:
    """Render the image upload and OCR workflow."""
    if "last_ocr" not in st.session_state:
        st.session_state["last_ocr"] = None

    uploaded_file = st.file_uploader(
        "Upload an image (JPG, PNG, WEBP, BMP, TIFF)",
        type=IMAGE_UPLOAD_TYPES,
        key="image_uploader",
    )

    if uploaded_file is None:
        st.info("Upload a JPG, PNG, WEBP, BMP, or TIFF image to begin.")
        return

    image_bytes = uploaded_file.getvalue()
    image_hash = _compute_bytes_hash(image_bytes)

    try:
        bgr_image = decode_image_bytes(image_bytes)
    except ValueError as exc:
        st.error(f"Invalid image file: {exc}")
        return

    mode_label = st.radio(
        "Recognition Mode",
        options=list(MODE_OPTIONS.keys()),
        horizontal=True,
        key="image_mode_radio",
    )
    ocr_mode = MODE_OPTIONS[mode_label]

    extract_clicked = st.button("Extract Text", type="primary", key="image_extract_btn")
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
                "Transcribing via GLM-OCR API..."
                if ocr_mode == "glm"
                else "Transcribing handwriting via OpenRouter..."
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
        _render_image_results(bgr_image, st.session_state["last_ocr"]["result"], uploaded_file.name)
    else:
        st.subheader("Uploaded Image")
        st.image(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), use_container_width=True)


def _run_video_ocr_ui() -> None:
    """Render the video upload and frame-sampled OCR workflow."""
    if "last_video_ocr" not in st.session_state:
        st.session_state["last_video_ocr"] = None

    uploaded_video = st.file_uploader(
        "Upload a video (MP4, MOV, AVI, MKV, WEBM)",
        type=VIDEO_UPLOAD_TYPES,
        key="video_uploader",
    )

    if uploaded_video is None:
        st.info("Upload a video file (MP4, MOV, AVI, MKV, WEBM) to extract text across frames.")
        return

    video_bytes = uploaded_video.getvalue()
    video_hash = _compute_bytes_hash(video_bytes)

    st.subheader("Uploaded Video")
    st.video(video_bytes)

    mode_label = st.radio(
        "Recognition Mode",
        options=list(MODE_OPTIONS.keys()),
        horizontal=True,
        key="video_mode_radio",
    )
    ocr_mode = MODE_OPTIONS[mode_label]

    opt_col1, opt_col2 = st.columns(2)
    with opt_col1:
        sample_interval = st.slider(
            "Sample Interval (seconds)",
            min_value=0.5,
            max_value=10.0,
            value=1.0,
            step=0.5,
            help="Extract and analyze one frame every N seconds.",
        )
    with opt_col2:
        max_frames = st.slider(
            "Max Sampled Frames",
            min_value=5,
            max_value=300,
            value=60,
            step=5,
            help="Safety cap on how many frames to evaluate from the video.",
        )

    dedup_col1, dedup_col2 = st.columns(2)
    with dedup_col1:
        deduplicate_frames = st.checkbox(
            "Skip visually similar frames",
            value=True,
            help="Avoid redundant OCR calls when consecutive sampled frames are nearly identical.",
        )
    with dedup_col2:
        deduplicate_text = st.checkbox(
            "Merge repeated consecutive text",
            value=True,
            help="Combine adjacent frames that contain the same text into one timestamp span.",
        )

    cache_key = (
        video_hash,
        ocr_mode,
        sample_interval,
        max_frames,
        deduplicate_frames,
        deduplicate_text,
    )
    last_video_ocr = st.session_state["last_video_ocr"]
    already_cached = last_video_ocr is not None and last_video_ocr["cache_key"] == cache_key

    extract_clicked = st.button("Extract Text from Video", type="primary", key="video_extract_btn")
    if extract_clicked and not already_cached:
        progress_bar = st.progress(0.0, text="Initializing video OCR...")
        try:
            reader = load_ocr_reader() if ocr_mode == "printed" else None

            def on_progress(current: int, total: int) -> None:
                ratio = min(1.0, current / max(1, total))
                progress_bar.progress(ratio, text=f"Analyzing frame {current} of ~{total}...")

            result = extract_text_from_video_bytes(
                video_bytes,
                filename=uploaded_video.name,
                reader=reader,
                mode=ocr_mode,
                sample_interval_sec=sample_interval,
                max_frames=max_frames,
                deduplicate_frames=deduplicate_frames,
                deduplicate_text=deduplicate_text,
                progress_callback=on_progress,
            )
            st.session_state["last_video_ocr"] = {
                "cache_key": cache_key,
                "result": result,
            }
            already_cached = True
        except (ValueError, RuntimeError) as exc:
            st.error(f"Video OCR failed: {exc}")
            return
        finally:
            progress_bar.empty()

    if already_cached:
        _render_video_results(st.session_state["last_video_ocr"]["result"], uploaded_video.name)


def main() -> None:
    """Render the Lensora AI Streamlit interface."""
    st.set_page_config(page_title="Lensora AI — Image & Video OCR", layout="wide")
    st.title("Lensora AI")
    st.caption("Local EasyOCR for printed text · OpenRouter Vision AI for handwriting · Video frame OCR")

    input_type = st.radio(
        "Input Type",
        options=["Image", "Video"],
        horizontal=True,
        key="input_type_radio",
    )

    if input_type == "Video":
        _run_video_ocr_ui()
    else:
        _run_image_ocr_ui()


if __name__ == "__main__":
    main()
