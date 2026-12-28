"""Чтение переменных окружения и общие лимиты Worker'ов."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional

from .errors import WorkerError


def text(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def integer(env: Mapping[str, str], name: str, default: int, minimum: int, maximum: int) -> int:
    return int(_number(env, name, default, minimum, maximum, as_int=True))


def decimal(env: Mapping[str, str], name: str, default: float, minimum: float, maximum: float) -> float:
    return float(_number(env, name, default, minimum, maximum, as_int=False))


def _number(env, name, default, minimum, maximum, as_int):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip()) if as_int else float(raw.strip())
    except ValueError:
        raise WorkerError("backend_misconfigured", "%s must be a number" % name)
    if value < minimum or value > maximum:
        raise WorkerError(
            "backend_misconfigured",
            "%s must be between %s and %s" % (name, minimum, maximum),
        )
    return value


def flag(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class ArtifactConfig:
    mode: str
    directory: str
    url_base: str
    ttl_seconds: int
    max_bytes: int


def artifact_config(env: Mapping[str, str], default_max_bytes: int) -> ArtifactConfig:
    mode = text(env, "WORKER_OUTPUT_MODE", "base64").lower()
    if mode not in ("base64", "artifact"):
        raise WorkerError("backend_misconfigured", "WORKER_OUTPUT_MODE must be base64 or artifact")
    url_base = text(env, "WORKER_ARTIFACT_URL_BASE", "").rstrip("/")
    if mode == "artifact" and not url_base.startswith("https://"):
        raise WorkerError(
            "backend_misconfigured",
            "WORKER_OUTPUT_MODE=artifact requires WORKER_ARTIFACT_URL_BASE=https://...",
        )
    return ArtifactConfig(
        mode=mode,
        directory=text(env, "WORKER_ARTIFACT_DIR", "/tmp/gpu-worker-artifacts"),
        url_base=url_base,
        ttl_seconds=integer(env, "WORKER_ARTIFACT_TTL_SECONDS", 900, 60, 86400),
        max_bytes=integer(env, "WORKER_MAX_ARTIFACT_BYTES", default_max_bytes, 1024, 2_147_483_648),
    )


def backend_name(env: Mapping[str, str], allowed, default: str) -> str:
    value = text(env, "WORKER_BACKEND", default).lower()
    if value not in allowed:
        raise WorkerError("backend_misconfigured", "WORKER_BACKEND must be one of %s" % (allowed,))
    if value == "mock" and not flag(env, "ALLOW_MOCK_BACKEND", False):
        raise WorkerError(
            "backend_misconfigured",
            "WORKER_BACKEND=mock requires ALLOW_MOCK_BACKEND=1 (tests only)",
        )
    return value


def environ() -> Mapping[str, str]:
    return os.environ
