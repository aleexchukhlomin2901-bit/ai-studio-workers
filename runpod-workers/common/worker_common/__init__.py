"""Общая инфраструктура GPU-Worker'ов AI Production Studio.

Пакет используется тремя Worker'ами (flux2-klein, ace-step, video) и не зависит
от тяжёлых ML-библиотек: torch/diffusers импортируются только внутри backend'ов.
Voice Worker (qwen3-tts) оставлен как есть — он написан раньше и является
референсной реализацией; миграцию на общий пакет можно сделать без изменения
контракта задачи (см. docs/architecture/gpu-production-infrastructure.md).
"""

from .envelope import ArtifactStore, build_envelope
from .errors import WorkerError
from .logging_utils import configure_logging, get_logger, sanitize
from .media import make_png, probe_mp4, probe_png, probe_wav
from .png import verify_png_integrity
from .service import InferenceOutput, Service

__all__ = [
    "ArtifactStore",
    "build_envelope",
    "WorkerError",
    "configure_logging",
    "get_logger",
    "sanitize",
    "make_png",
    "probe_mp4",
    "probe_png",
    "probe_wav",
    "verify_png_integrity",
    "InferenceOutput",
    "Service",
]
