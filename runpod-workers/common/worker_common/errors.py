"""Ошибки Worker'а: код + безопасное сообщение.

Коды намеренно совпадают по смыслу с ошибками приложения, чтобы адаптеры
(ImageProvider/MusicProvider/TtsProvider) не изобретали собственный словарь.
"""

from __future__ import annotations

CODES = frozenset(
    {
        "invalid_request",
        "invalid_text",
        "invalid_image",
        "invalid_audio",
        "invalid_video",
        "invalid_parameter",
        "unsupported_language",
        "unsupported_voice",
        "model_mismatch",
        "backend_misconfigured",
        "model_load_failed",
        "synthesis_failed",
        "generation_failed",
        "duration_limit_exceeded",
        "job_timeout",
        "artifact_write_failed",
        "artifact_too_large",
    }
)


class WorkerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        if code not in CODES:
            raise ValueError("unknown worker error code: %s" % code)
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message}
