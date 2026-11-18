"""Check connectivity to the configured NVIDIA chat model."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from langchain_nvidia_ai_endpoints import ChatNVIDIA

BACKEND_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_ROOT / ".env"
NVIDIA_ENDPOINT = "https://integrate.api.nvidia.com/v1"
TEST_MESSAGE = "Hello! Reply with exactly: NVIDIA API connection successful."


def _error_status(error: Exception) -> str:
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "status_code", None)
    return str(status_code) if status_code is not None else "unavailable"


def _redact_credentials(message: str, api_key: str | None) -> str:
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)(bearer\s+)[A-Za-z0-9._\-]+",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(r"\bnvapi-[A-Za-z0-9_-]+\b", "[REDACTED]", message)
    return message


def _safe_error_message(error: Exception, api_key: str | None) -> str:
    return _redact_credentials(str(error), api_key) or type(error).__name__


def main() -> int:
    """Make one small chat request and report success or a safe error."""
    file_config = dotenv_values(ENV_FILE) if ENV_FILE.is_file() else {}
    model_name = (
        os.environ.get("NVIDIA_MODEL")
        or file_config.get("NVIDIA_MODEL")
        or os.environ.get("MODEL")
        or file_config.get("MODEL")
    )
    api_key = os.environ.get("NVIDIA_API_KEY") or file_config.get("NVIDIA_API_KEY")

    if not model_name or not api_key:
        missing = [
            name
            for name, value in (
                ("NVIDIA_MODEL", model_name),
                ("NVIDIA_API_KEY", api_key),
            )
            if not value
        ]
        print("API connection: FAILED")
        print("HTTP status code: unavailable")
        print(
            "Error: Missing "
            + ", ".join(missing)
            + f" in {ENV_FILE} or the process environment."
        )
        return 1

    try:
        chat = ChatNVIDIA(
            model=model_name,
            api_key=api_key,
            base_url=NVIDIA_ENDPOINT,
            temperature=0.1,
            max_completion_tokens=64,
        )
        start_time = time.perf_counter()
        response: Any = chat.invoke(TEST_MESSAGE)
        elapsed_seconds = time.perf_counter() - start_time
        content = response.content if hasattr(response, "content") else response

        print("API connection: SUCCESS")
        print(f"Model name: {model_name}")
        print(f"Response from NVIDIA: {_redact_credentials(str(content), api_key)}")
        print(f"Response time: {elapsed_seconds:.2f} seconds")
        return 0
    except Exception as error:
        print("API connection: FAILED")
        print(f"HTTP status code: {_error_status(error)}")
        print(f"Error: {_safe_error_message(error, api_key)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
