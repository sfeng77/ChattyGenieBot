from __future__ import annotations

import base64
import logging
from typing import Optional
from urllib.parse import urlparse, urlunparse

import httpx
from openai import AsyncOpenAI

from app.config import Settings

LOGGER = logging.getLogger(__name__)


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Best-effort HTTP status extraction for logging."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    if response is not None:
        response_code = getattr(response, "status_code", None)
        if isinstance(response_code, int):
            return response_code
    return None


async def analyze_image(
    image_bytes: bytes,
    caption: Optional[str],
    settings: Settings,
    *,
    mime_type: str = "image/jpeg",
    temperature: Optional[float] = None,
    max_output_tokens: int = 512,
) -> str:
    """Call the configured vision model and return the textual answer."""
    prompt_text = (caption or "Describe this image.").strip() or "Describe this image."
    encoded = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{encoded}"
    system_prompt = settings.vision_system_prompt.strip() or "You are a concise vision assistant."
    request_temperature = temperature if temperature is not None else settings.vision_temperature

    LOGGER.info(
        "Calling vision model",
        extra={
            "model": settings.vision_model,
            "temperature": request_temperature,
            "prompt_preview": prompt_text[:80],
            "image_bytes": len(image_bytes),
        },
    )

    client_params = {"api_key": settings.openai_api_key, "timeout": settings.vision_timeout}
    if settings.openai_api_base:
        client_params["base_url"] = settings.openai_api_base

    input_messages = [
        {
            "role": "system",
            "content": [
                {"type": "input_text", "text": system_prompt},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt_text},
                {"type": "input_image", "image_url": data_url},
            ],
        },
    ]

    async with AsyncOpenAI(**client_params) as client:
        try:
            response = await client.responses.create(
                model=settings.vision_model,
                input=input_messages,
                temperature=request_temperature,
                max_output_tokens=max_output_tokens,
            )
            text = _extract_text_from_response(response)
            LOGGER.info("Vision model response received")
            return text
        except Exception as exc:  # noqa: BLE001
            status = _extract_status_code(exc)
            LOGGER.exception(
                "Vision responses endpoint failed (status=%s): %s; attempting chat fallback",
                status if status is not None else "n/a",
                exc,
                extra={
                    "error_type": type(exc).__name__,
                    "status_code": status,
                    "error_message": str(exc),
                },
                exc_info=True,
            )
            fallback_text = await _run_chat_fallback(
                client=client,
                model=settings.vision_model,
                system_prompt=system_prompt,
                prompt_text=prompt_text,
                data_url=data_url,
                temperature=request_temperature,
                max_output_tokens=max_output_tokens,
            )
            if fallback_text:
                LOGGER.info("Vision model response received via chat fallback")
                return fallback_text
            ollama_chat_url = _resolve_ollama_chat_url(settings.openai_api_base)
            if ollama_chat_url:
                native_text = await _run_ollama_native_chat(
                    chat_url=ollama_chat_url,
                    model=settings.vision_model,
                    system_prompt=system_prompt,
                    prompt_text=prompt_text,
                    image_base64=encoded,
                    temperature=request_temperature,
                    max_output_tokens=max_output_tokens,
                    timeout=settings.vision_timeout,
                )
                if native_text:
                    LOGGER.info("Vision model response received via Ollama native fallback")
                    return native_text
            raise


def _extract_text_from_response(response: object) -> str:
    output = getattr(response, "output", None)
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict):
                content_parts = item.get("content", [])
            else:
                content_parts = getattr(item, "content", []) or []
            if not isinstance(content_parts, list):
                continue
            for piece in content_parts:
                if isinstance(piece, dict):
                    piece_type = piece.get("type")
                    piece_text = piece.get("text")
                else:
                    piece_type = getattr(piece, "type", None)
                    piece_text = getattr(piece, "text", None)
                if piece_type in {"output_text", "text"} and isinstance(piece_text, str):
                    text = piece_text.strip()
                    if text:
                        return text

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    raise RuntimeError("vision model returned no text output")


def _resolve_ollama_chat_url(openai_base_url: str | None) -> str | None:
    if not openai_base_url:
        return None
    try:
        parsed = urlparse(openai_base_url.strip())
    except Exception:  # noqa: BLE001
        return None
    host = (parsed.hostname or "").lower()
    if host not in {"localhost", "127.0.0.1", "::1"}:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None

    base_path = (parsed.path or "").rstrip("/")
    if base_path.endswith("/v1"):
        base_path = base_path[:-3]
    chat_path = f"{base_path}/api/chat" if base_path else "/api/chat"
    return urlunparse((parsed.scheme, parsed.netloc, chat_path, "", "", ""))


async def _run_ollama_native_chat(
    *,
    chat_url: str,
    model: str,
    system_prompt: str,
    prompt_text: str,
    image_base64: str,
    temperature: float,
    max_output_tokens: int,
    timeout: float,
) -> Optional[str]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_text, "images": [image_base64]},
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_output_tokens,
        },
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(chat_url, json=payload)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:  # noqa: BLE001
        status = _extract_status_code(exc)
        LOGGER.error(
            "Ollama native chat fallback failed (status=%s): %s",
            status if status is not None else "n/a",
            exc,
            extra={
                "error_type": type(exc).__name__,
                "status_code": status,
                "error_message": str(exc),
                "chat_url": chat_url,
            },
        )
        return None

    message = data.get("message") if isinstance(data, dict) else None
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    response_text = data.get("response") if isinstance(data, dict) else None
    if isinstance(response_text, str) and response_text.strip():
        return response_text.strip()
    return None


async def _run_chat_fallback(
    *,
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    prompt_text: str,
    data_url: str,
    temperature: float,
    max_output_tokens: int,
) -> Optional[str]:
    """Try chat.completions as a fallback when responses.create is unavailable."""

    primary_messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    legacy_messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": data_url},
            ],
        },
    ]

    chat = None
    last_error: Exception | None = None
    for messages in (primary_messages, legacy_messages):
        try:
            chat = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_output_tokens,
            )
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue

    if chat is None:
        fallback_status = _extract_status_code(last_error) if last_error is not None else None
        LOGGER.error(
            "Chat fallback failed (status=%s): %s",
            fallback_status if fallback_status is not None else "n/a",
            last_error if last_error is not None else "unknown error",
            extra={
                "error_type": type(last_error).__name__ if last_error is not None else "unknown",
                "status_code": fallback_status,
                "error_message": str(last_error) if last_error is not None else "unknown error",
            },
        )
        return None

    for choice in chat.choices or []:
        message_obj = getattr(choice, "message", None)
        if message_obj is None:
            continue
        content = getattr(message_obj, "content", None)
        if isinstance(content, str):
            text = content.strip()
            if text:
                return text
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text_value = item.get("text") or item.get("content")
                    if isinstance(text_value, str) and text_value.strip():
                        parts.append(text_value.strip())
            if parts:
                return " ".join(parts).strip()
    return None
