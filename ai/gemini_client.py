"""Google Gemini API wrapper using the official google-genai SDK."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class GeminiServiceError(Exception):
    """Raised when a Gemini API call fails."""

    def __init__(self, message: str, code: str = "AI_UPSTREAM_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class GeminiClient:
    """Thread-safe wrapper around google.genai.Client with retries and strict key isolation."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-4-hydrogen",
        timeout_seconds: int = 30,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        if self._api_key in {"MY_GEMINI_API_KEY", "your-gemini-api-key", ""}:
            self._api_key = ""
        self._model = (model or "gemini-4-hydrogen").strip()
        self._timeout_seconds = max(5, int(timeout_seconds))
        self._client: Any = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self) -> Any:
        if not self._api_key:
            raise GeminiServiceError(
                "Gemini API key is not configured.", code="AI_NOT_CONFIGURED"
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    headers={"User-Agent": "aistudio-build"},
                    timeout=self._timeout_seconds * 1000,
                ),
            )
        return self._client

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        response_mime_type: Optional[str] = None,
        max_retries: int = 2,
    ) -> str:
        """Call Gemini generate_content with exponential backoff on transient failures."""
        client = self._get_client()
        from google.genai import types

        config_kwargs: Dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type

        gen_config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=gen_config,
                )
                text = getattr(response, "text", None)
                if not text:
                    raise GeminiServiceError(
                        "Gemini returned an empty response.", code="AI_EMPTY_RESPONSE"
                    )
                return text.strip()
            except GeminiServiceError:
                raise
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).upper()
                # Do not retry auth/invalid-key/bad-model client errors
                if any(tok in err_str for tok in ("API_KEY_INVALID", "PERMISSION_DENIED", "403", "400", "404")):
                    break
                if attempt < max_retries:
                    time.sleep(0.5 * (2**attempt))

        logger.warning("Gemini API call failed: %s", type(last_exc).__name__ if last_exc else "Unknown")
        raise GeminiServiceError(
            "AI interpretation service is temporarily unavailable.",
            code="AI_UPSTREAM_ERROR",
        )

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Request structured JSON output from Gemini and safely parse it."""
        raw = self.generate_text(
            prompt,
            system_instruction=system_instruction,
            response_mime_type="application/json",
        )
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object.")
            return parsed
        except Exception as exc:
            raise GeminiServiceError(
                "AI response could not be parsed as structured JSON.",
                code="AI_INVALID_JSON",
            ) from exc
