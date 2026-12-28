"""Логи и очистка секретов (общая реализация для всех Worker'ов)."""

from __future__ import annotations

import logging
import os
import re
from typing import Iterable, Mapping, Optional

SECRET_ENV_NAMES = (
    "RUNPOD_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "WORKER_ARTIFACT_TOKEN",
    "WORKER_ARTIFACT_URL_BASE",
)

_TOKEN_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{8,}"),
    re.compile(r"rpa_[A-Za-z0-9]{8,}"),
    re.compile(r"sk-[A-Za-z0-9]{8,}"),
)

REDACTED = "[redacted]"


def _secret_values(env: Mapping[str, str]) -> Iterable[str]:
    for name in SECRET_ENV_NAMES:
        value = env.get(name, "")
        if isinstance(value, str) and len(value) >= 6:
            yield value


def sanitize(text: str, env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    result = str(text)
    for value in _secret_values(source):
        result = result.replace(value, REDACTED)
    for pattern in _TOKEN_PATTERNS:
        result = pattern.sub(REDACTED, result)
    return result


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_logger(name: str = "gpu-worker") -> logging.Logger:
    return logging.getLogger(name)
