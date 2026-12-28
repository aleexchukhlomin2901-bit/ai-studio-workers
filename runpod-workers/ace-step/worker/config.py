"""Конфигурация Worker'а ACE-Step."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from worker_common.env import ArtifactConfig, artifact_config, backend_name, decimal, flag, integer, text
from worker_common.errors import WorkerError

MODELS_CONFIG = Path(__file__).resolve().parent.parent / "config" / "models.json"
BACKENDS = ("ace-step", "mock")


@dataclass(frozen=True)
class MusicConfig:
    backend: str
    model_id: str
    checkpoint_dir: str
    device_id: int
    dtype: str
    torch_compile: bool
    cpu_offload: bool
    quantized: bool
    overlapped_decode: bool
    allow_mock_backend: bool
    skip_warmup: bool
    log_level: str
    default_duration: float
    default_steps: int
    default_guidance: float
    scheduler_type: str
    cfg_type: str
    omega_scale: float
    min_duration: float
    max_duration: float
    max_prompt_chars: int
    max_lyrics_chars: int
    min_steps: int
    max_steps: int
    min_guidance: float
    max_guidance: float
    sample_rate: int
    max_job_seconds: float
    artifacts: ArtifactConfig

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "device_id": self.device_id,
            "dtype": self.dtype,
            "torch_compile": self.torch_compile,
            "cpu_offload": self.cpu_offload,
            "default_steps": self.default_steps,
            "duration_range": [self.min_duration, self.max_duration],
            "sample_rate": self.sample_rate,
            "output_mode": self.artifacts.mode,
        }


def load_models(path: Optional[Path] = None) -> Dict[str, Any]:
    target = Path(path) if path is not None else MODELS_CONFIG
    try:
        with open(target, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        raise WorkerError("backend_misconfigured", "cannot read model config")
    if not isinstance(data, dict):
        raise WorkerError("backend_misconfigured", "model config must be a JSON object")
    return data


def build_config(env: Optional[Mapping[str, str]] = None) -> MusicConfig:
    source: Mapping[str, str] = os.environ if env is None else env
    models = load_models(Path(text(source, "WORKER_MODELS_CONFIG", str(MODELS_CONFIG))))
    try:
        limits = dict(models["limits"])
        defaults = dict(models["defaults"])
        model_id = str(models["model_id"])
        sample_rate = int(dict(models["output"])["sample_rate"])
    except (KeyError, TypeError, ValueError):
        raise WorkerError("backend_misconfigured", "model config is incomplete")

    return MusicConfig(
        backend=backend_name(source, BACKENDS, "ace-step"),
        model_id=model_id,
        checkpoint_dir=text(source, "WORKER_CHECKPOINT_DIR", "/app/checkpoints"),
        device_id=integer(source, "WORKER_DEVICE_ID", 0, 0, 7),
        dtype=text(source, "WORKER_DTYPE", "bfloat16"),
        torch_compile=flag(source, "WORKER_TORCH_COMPILE", False),
        cpu_offload=flag(source, "WORKER_CPU_OFFLOAD", False),
        quantized=flag(source, "WORKER_QUANTIZED", False),
        overlapped_decode=flag(source, "WORKER_OVERLAPPED_DECODE", False),
        allow_mock_backend=flag(source, "ALLOW_MOCK_BACKEND", False),
        skip_warmup=flag(source, "WORKER_SKIP_WARMUP", False),
        log_level=text(source, "WORKER_LOG_LEVEL", "INFO").upper(),
        default_duration=decimal(
            source, "WORKER_DEFAULT_DURATION", float(defaults["audio_duration"]), 5.0, 240.0
        ),
        default_steps=integer(source, "WORKER_DEFAULT_STEPS", int(defaults["infer_step"]), 8, 120),
        default_guidance=decimal(
            source, "WORKER_DEFAULT_GUIDANCE", float(defaults["guidance_scale"]), 1.0, 30.0
        ),
        scheduler_type=text(source, "WORKER_SCHEDULER", str(defaults["scheduler_type"])),
        cfg_type=text(source, "WORKER_CFG_TYPE", str(defaults["cfg_type"])),
        omega_scale=decimal(source, "WORKER_OMEGA_SCALE", float(defaults["omega_scale"]), 0.0, 100.0),
        min_duration=decimal(
            source, "WORKER_MIN_DURATION", float(limits["min_duration_seconds"]), 1.0, 120.0
        ),
        max_duration=decimal(
            source, "WORKER_MAX_DURATION", float(limits["max_duration_seconds"]), 10.0, 240.0
        ),
        max_prompt_chars=integer(
            source, "WORKER_MAX_PROMPT_CHARS", int(limits["max_prompt_chars"]), 50, 4000
        ),
        max_lyrics_chars=integer(
            source, "WORKER_MAX_LYRICS_CHARS", int(limits["max_lyrics_chars"]), 0, 12000
        ),
        min_steps=integer(source, "WORKER_MIN_STEPS", int(limits["min_steps"]), 1, 40),
        max_steps=integer(source, "WORKER_MAX_STEPS", int(limits["max_steps"]), 20, 200),
        min_guidance=decimal(source, "WORKER_MIN_GUIDANCE", float(limits["min_guidance"]), 0.0, 10.0),
        max_guidance=decimal(source, "WORKER_MAX_GUIDANCE", float(limits["max_guidance"]), 5.0, 50.0),
        sample_rate=sample_rate,
        max_job_seconds=decimal(
            source, "WORKER_MAX_JOB_SECONDS", float(limits["max_job_seconds"]), 10.0, 3600.0
        ),
        artifacts=artifact_config(source, int(limits["max_artifact_bytes"])),
    )
