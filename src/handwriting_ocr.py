"""Handwriting recognition module using OpenRouter free vision models."""

import base64
import os
from typing import Any

import cv2
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_HANDWRITING_MODELS = (
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
)
HANDWRITING_PROMPT = (
    "Transcribe all handwritten and printed text visible in this image accurately, "
    "preserving line breaks and reading order. Output ONLY the transcribed text "
    "with no markdown formatting, commentary, or extra explanation."
)


def get_openrouter_api_key(override_key: str | None = None) -> str:
    """Resolve OpenRouter API key from an explicit override or .env / environment."""
    load_dotenv()
    api_key = (override_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
    if not api_key or api_key == "your_openrouter_api_key_here":
        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured. Add it to your .env file (see .env.example)."
        )
    return api_key


def encode_bgr_to_data_url(bgr_image: np.ndarray) -> str:
    """Encode an OpenCV BGR image into a JPEG base64 data URL."""
    success, buffer = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ValueError("Failed to encode image for OpenRouter request.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_handwriting_openrouter(
    bgr_image: np.ndarray,
    api_key: str | None = None,
    models: tuple[str, ...] = DEFAULT_HANDWRITING_MODELS,
) -> dict[str, Any]:
    """Send an image to OpenRouter free vision models with automatic fallback."""
    resolved_key = get_openrouter_api_key(override_key=api_key)
    data_url = encode_bgr_to_data_url(bgr_image)

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=resolved_key,
        timeout=25.0,
        max_retries=0,
        default_headers={"X-Title": "Lensora AI"},
    )

    errors: list[str] = []
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": HANDWRITING_PROMPT},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]

    for model_id in models:
        try:
            try:
                response = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=1536,
                    extra_body={"reasoning": {"effort": "none"}},
                )
            except Exception as inner_exc:
                # Some non-reasoning endpoints may reject the optional reasoning field.
                if "reasoning" in str(inner_exc).lower():
                    response = client.chat.completions.create(
                        model=model_id,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=1536,
                    )
                else:
                    raise
            content = (response.choices[0].message.content or "").strip()
            if content:
                actual_model = getattr(response, "model", None) or model_id
                return {"text": content, "model_used": actual_model}
            errors.append(f"{model_id}: returned empty response")
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")

    raise RuntimeError(
        "OpenRouter handwriting recognition failed across all models: " + " | ".join(errors)
    )
