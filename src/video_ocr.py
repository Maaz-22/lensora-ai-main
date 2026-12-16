"""Video text extraction module powered by OpenCV frame sampling and Lensora OCR."""

from collections.abc import Callable
from pathlib import Path
import tempfile
from typing import Any

import cv2
import numpy as np

from src.image_processing import draw_bounding_boxes
from src.ocr_engine import VALID_OCR_MODES, extract_text_from_image, get_reader

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def validate_video_path(video_path: str | Path) -> Path:
    """Validate that the given path exists, is a file, and has a supported video extension."""
    if not video_path or not str(video_path).strip():
        raise ValueError("Video path cannot be empty.")

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
        )

    return path


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS (or HH:MM:SS for videos >= 1 hour)."""
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SRT timestamp notation (HH:MM:SS,mmm)."""
    clamped_ms = max(0, int(round(seconds * 1000)))
    hours, rem_ms = divmod(clamped_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, millis = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _frames_are_similar(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    diff_threshold: float = 2.5,
) -> bool:
    """Return True if two BGR frames are visually similar based on downscaled gray diff."""
    small_a = cv2.cvtColor(cv2.resize(frame_a, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    small_b = cv2.cvtColor(cv2.resize(frame_b, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    mean_diff = float(np.mean(cv2.absdiff(small_a, small_b)))
    return mean_diff < diff_threshold


def _normalize_text(text: str) -> str:
    """Normalize text for deduplication across consecutive video frames."""
    return " ".join(text.lower().split())


def _build_srt_output(timeline: list[dict[str, Any]], default_step_sec: float) -> str:
    """Build an SRT subtitle string from deduplicated timeline entries."""
    blocks: list[str] = []
    for idx, entry in enumerate(timeline, start=1):
        start_sec = float(entry["timestamp_sec"])
        end_sec = max(float(entry["end_timestamp_sec"]), start_sec + default_step_sec)
        blocks.append(
            f"{idx}\n"
            f"{format_srt_timestamp(start_sec)} --> {format_srt_timestamp(end_sec)}\n"
            f"{entry['text']}"
        )
    return "\n\n".join(blocks)


def _create_annotated_frame(ocr_result: dict[str, Any]) -> np.ndarray:
    """Return an annotated BGR frame when bounding boxes exist, else the oriented frame."""
    oriented_bgr = ocr_result["oriented_image"]
    boxed = [d for d in ocr_result["detections"] if d.get("bbox") is not None]
    if boxed:
        return draw_bounding_boxes(oriented_bgr, boxed)
    return oriented_bgr


def extract_text_from_video_path(
    video_path: str | Path,
    reader: Any | None = None,
    mode: str = "printed",
    sample_interval_sec: float = 1.0,
    max_frames: int | None = None,
    deduplicate_frames: bool = True,
    deduplicate_text: bool = True,
    frame_diff_threshold: float = 2.5,
    preprocess: bool = True,
    api_key: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Sample frames from a video file and extract timestamped text using Lensora OCR."""
    path = validate_video_path(video_path)
    if mode not in VALID_OCR_MODES:
        raise ValueError(f"Unsupported OCR mode '{mode}'. Choose from: {', '.join(VALID_OCR_MODES)}")
    if sample_interval_sec <= 0:
        raise ValueError("sample_interval_sec must be greater than 0.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be greater than 0 when specified.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Failed to open video file (corrupt or unsupported codec): {path}")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if 0.0 < raw_fps <= 240.0 else 30.0
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        frame_step = max(1, int(round(fps * sample_interval_sec)))

        estimated_samples = max(1, (total_frames + frame_step - 1) // frame_step) if total_frames > 0 else 1
        if max_frames is not None:
            estimated_samples = min(estimated_samples, max_frames)

        active_reader = reader or (get_reader(["en"]) if mode == "printed" else None)

        timeline: list[dict[str, Any]] = []
        last_ocr_frame: np.ndarray | None = None
        last_norm_text: str = ""

        frame_idx = 0
        sampled_frames = 0
        skipped_similar_frames = 0
        ocr_processed_frames = 0
        last_read_idx = -1

        while True:
            if max_frames is not None and sampled_frames >= max_frames:
                break

            if frame_idx % frame_step == 0:
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None or frame_bgr.size == 0:
                    break

                last_read_idx = frame_idx
                sampled_frames += 1
                timestamp_sec = frame_idx / fps

                if progress_callback is not None:
                    progress_callback(sampled_frames, max(estimated_samples, sampled_frames))

                if (
                    deduplicate_frames
                    and last_ocr_frame is not None
                    and _frames_are_similar(last_ocr_frame, frame_bgr, diff_threshold=frame_diff_threshold)
                ):
                    skipped_similar_frames += 1
                    if deduplicate_text and timeline and last_norm_text:
                        timeline[-1]["end_timestamp_sec"] = timestamp_sec
                    frame_idx += 1
                    continue

                last_ocr_frame = frame_bgr
                ocr_processed_frames += 1

                ocr_result = extract_text_from_image(
                    frame_bgr,
                    source_name=f"{path.name}#frame_{frame_idx}",
                    reader=active_reader,
                    preprocess=preprocess,
                    mode=mode,
                    api_key=api_key,
                )
                extracted_text = ocr_result["full_text"].strip()
                norm_text = _normalize_text(extracted_text)

                if not norm_text:
                    last_norm_text = ""
                elif deduplicate_text and timeline and norm_text == last_norm_text:
                    timeline[-1]["end_timestamp_sec"] = timestamp_sec
                else:
                    last_norm_text = norm_text
                    timeline.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp_sec": timestamp_sec,
                            "end_timestamp_sec": timestamp_sec,
                            "timestamp_label": format_timestamp(timestamp_sec),
                            "text": extracted_text,
                            "detections": ocr_result["detections"],
                            "annotated_frame": _create_annotated_frame(ocr_result),
                            "model_used": ocr_result["model_used"],
                        }
                    )
            else:
                if not cap.grab():
                    break
                last_read_idx = frame_idx

            frame_idx += 1

        observed_total_frames = max(total_frames, last_read_idx + 1)
        duration_sec = observed_total_frames / fps if fps > 0 else 0.0
    finally:
        cap.release()

    full_text = "\n".join(
        f"[{entry['timestamp_label']}] {entry['text']}" for entry in timeline
    )
    plain_text = "\n\n".join(entry["text"] for entry in timeline)
    srt_text = _build_srt_output(timeline, default_step_sec=sample_interval_sec)

    return {
        "video_path": str(path),
        "mode": mode,
        "video_meta": {
            "fps": round(fps, 2),
            "frame_count": observed_total_frames,
            "duration_sec": round(duration_sec, 2),
            "duration_label": format_timestamp(duration_sec),
            "sample_interval_sec": sample_interval_sec,
            "sampled_frames": sampled_frames,
            "skipped_similar_frames": skipped_similar_frames,
            "ocr_processed_frames": ocr_processed_frames,
        },
        "timeline": timeline,
        "full_text": full_text,
        "plain_text": plain_text,
        "srt_text": srt_text,
    }


def extract_text_from_video_bytes(
    video_bytes: bytes,
    filename: str = "uploaded_video.mp4",
    reader: Any | None = None,
    mode: str = "printed",
    sample_interval_sec: float = 1.0,
    max_frames: int | None = None,
    deduplicate_frames: bool = True,
    deduplicate_text: bool = True,
    frame_diff_threshold: float = 2.5,
    preprocess: bool = True,
    api_key: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Extract timestamped text from uploaded video bytes via a temporary file."""
    if not video_bytes:
        raise ValueError("Uploaded video file is empty.")

    suffix = Path(filename).suffix.lower() or ".mp4"
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{suffix}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
        )

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(video_bytes)
            temp_path = Path(tmp_file.name)

        result = extract_text_from_video_path(
            temp_path,
            reader=reader,
            mode=mode,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            deduplicate_frames=deduplicate_frames,
            deduplicate_text=deduplicate_text,
            frame_diff_threshold=frame_diff_threshold,
            preprocess=preprocess,
            api_key=api_key,
            progress_callback=progress_callback,
        )
        result["video_path"] = filename
        return result
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
