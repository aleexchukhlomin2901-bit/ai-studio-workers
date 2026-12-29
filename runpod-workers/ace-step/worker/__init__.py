"""Сборка сервиса ACE-Step: валидация входа + адаптер модели."""

from __future__ import annotations

import time
from typing import Any, Dict, Mapping, Optional

from worker_common.envelope import ArtifactStore
from worker_common.errors import WorkerError
from worker_common.service import Adapter, Service
from worker_common.validation import (
    as_mapping,
    boolean,
    bounded_float,
    bounded_int,
    optional_text,
    request_id,
    require_text,
    seed as seed_value,
)

from .backends import create_adapter
from .config import MusicConfig, build_config

VERSION = "1.0.0"


def validate(payload: Any, config: MusicConfig) -> Dict[str, Any]:
    data = as_mapping(payload)
    prompt = require_text(data.get("prompt"), "prompt", config.max_prompt_chars)
    instrumental = boolean(data.get("instrumental"), "instrumental", True)
    lyrics = "" if instrumental else optional_text(
        data.get("lyrics"), "lyrics", config.max_lyrics_chars
    )

    duration = bounded_float(
        data.get("duration_seconds", data.get("duration")),
        "duration_seconds",
        config.default_duration,
        config.min_duration,
        config.max_duration,
    )
    steps = bounded_int(
        data.get("infer_step", data.get("steps")),
        "infer_step",
        config.default_steps,
        config.min_steps,
        config.max_steps,
    )
    guidance = bounded_float(
        data.get("guidance_scale"),
        "guidance_scale",
        config.default_guidance,
        config.min_guidance,
        config.max_guidance,
    )

    requested_model = optional_text(data.get("model"), "model", 128)
    if requested_model and requested_model != config.model_id:
        raise WorkerError(
            "model_mismatch",
            "worker serves %s, requested %r" % (config.model_id, requested_model),
        )

    # Диагностический флаг (G9.80): точность декодера для одной задачи.
    dcae_dtype = optional_text(data.get("dcae_dtype"), "dcae_dtype", 16).lower()
    if dcae_dtype not in ("", "float32", "float16", "bfloat16"):
        raise WorkerError(
            "invalid_parameter",
            "dcae_dtype must be float32, float16 or bfloat16",
        )

    return {
        "prompt": prompt,
        "lyrics": lyrics,
        "instrumental": instrumental,
        "duration_seconds": round(duration, 3),
        "infer_step": steps,
        "guidance_scale": guidance,
        "seed": seed_value(data.get("seed")),
        "request_id": request_id(data.get("request_id")),
        "dcae_dtype": dcae_dtype,
    }


def build_service(
    config: MusicConfig,
    adapter: Optional[Adapter] = None,
    clock=time.monotonic,
) -> Service:
    return Service(
        name="ace-step-runpod-worker",
        version=VERSION,
        model=config.model_id,
        adapter=adapter if adapter is not None else create_adapter(config),
        store=ArtifactStore(config.artifacts),
        validate=lambda payload: validate(payload, config),
        describe=config.describe,
        max_job_seconds=config.max_job_seconds,
        clock=clock,
    )


def create_service(env: Optional[Mapping[str, str]] = None) -> Service:
    config = build_config(env)
    service = build_service(config)
    if not config.skip_warmup:
        service.warmup()
    return service
