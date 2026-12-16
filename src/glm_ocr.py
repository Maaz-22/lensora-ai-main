"""GLM-OCR recognition module powered by https://glm-ocr.com/api/v1/parse."""

import json
import os
import re
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request
import uuid

import cv2
from dotenv import load_dotenv
import numpy as np

GLM_OCR_PARSE_URL = "https://glm-ocr.com/api/v1/parse"


def get_glm_api_key(override_key: str | None = None) -> str:
    """Resolve GLM_API_KEY from an explicit override or .env / environment."""
    load_dotenv(override=True)
    api_key = (override_key or os.getenv("GLM_API_KEY", "")).strip()
    if not api_key or api_key == "your_glm_api_key_here":
        raise RuntimeError(
            "GLM_API_KEY is not configured. Add it to your .env file (see .env.example)."
        )
    return api_key


def _clean_glm_markdown(text: str) -> str:
    """Remove GLM-OCR figure placeholder tags like ![](page=0,bbox=[...])."""
    cleaned = re.sub(r"!\[[^\]]*\]\(page=\d+,bbox=\[[^\]]*\]\)", "", text)
    return "\n".join(line for line in (ln.strip() for ln in cleaned.splitlines()) if line)


def _extract_text_from_payload(payload: Any) -> str:
    """Extract readable text from common glm-ocr.com JSON response shapes."""
    if isinstance(payload, str):
        return payload.strip()
    if not isinstance(payload, dict):
        return ""

    for key in ("text", "content", "markdown", "md", "result", "output"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            nested = _extract_text_from_payload(val)
            if nested:
                return nested

    data = payload.get("data")
    if isinstance(data, dict):
        nested = _extract_text_from_payload(data)
        if nested:
            return nested
    elif isinstance(data, list):
        parts = [_extract_text_from_payload(item) for item in data]
        joined = "\n".join(p for p in parts if p)
        if joined:
            return joined

    pages = payload.get("pages")
    if isinstance(pages, list):
        parts = [_extract_text_from_payload(p) for p in pages]
        joined = "\n".join(p for p in parts if p)
        if joined:
            return joined

    return ""


def _build_multipart_body(field_name: str, filename: str, content_type: str, file_bytes: bytes) -> tuple[bytes, str]:
    """Encode a single-file multipart/form-data request body using stdlib only."""
    boundary = f"----LensoraBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def extract_text_glm(
    bgr_image: np.ndarray,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Send an image to glm-ocr.com/api/v1/parse and return extracted text."""
    resolved_key = get_glm_api_key(override_key=api_key)
    parse_url = os.getenv("GLM_OCR_URL", GLM_OCR_PARSE_URL).strip() or GLM_OCR_PARSE_URL

    success, buffer = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ValueError("Failed to encode image for GLM-OCR request.")

    body, content_type = _build_multipart_body(
        field_name="file",
        filename="image.jpg",
        content_type="image/jpeg",
        file_bytes=buffer.tobytes(),
    )
    req = urllib_request.Request(
        parse_url,
        data=body,
        headers={
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": content_type,
            "Accept": "application/json",
            "User-Agent": "curl/8.5.0",
        },
        method="POST",
    )

    try:
        with urllib_request.urlopen(req, timeout=30.0) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
        raise RuntimeError(f"GLM-OCR API returned HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"GLM-OCR request failed: {exc}") from exc

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        text = raw_body.strip()
        if text:
            return {"text": text, "model_used": "glm-ocr.com"}
        raise RuntimeError("GLM-OCR returned an empty non-JSON response.")

    text = _clean_glm_markdown(_extract_text_from_payload(payload))
    model_used = payload.get("model", "glm-ocr.com") if isinstance(payload, dict) else "glm-ocr.com"
    if not text:
        if isinstance(payload, dict) and any(k in payload for k in ("markdown", "text", "content", "pages")):
            return {"text": "", "model_used": model_used}
        raise RuntimeError(f"GLM-OCR returned an unexpected response: {str(payload)[:300]}")

    return {"text": text, "model_used": model_used}
