"""Упаковка артефакта: base64 или файл+URL, единая для всех Worker'ов."""

from __future__ import annotations

import base64
import os
import tempfile
import time
from typing import Any, Dict, Optional

from .env import ArtifactConfig
from .errors import WorkerError


class ArtifactStore:
    def __init__(self, config: ArtifactConfig) -> None:
        self.config = config

    def store(self, data: bytes, fmt: str) -> Dict[str, str]:
        if not data:
            raise WorkerError("generation_failed", "model returned an empty artifact")
        if len(data) > self.config.max_bytes:
            raise WorkerError(
                "artifact_too_large",
                "artifact is %d bytes, limit is %d" % (len(data), self.config.max_bytes),
            )
        if self.config.mode == "artifact":
            return {"artifact_url": self._write(data, fmt)}
        return {"artifact_base64": base64.b64encode(data).decode("ascii")}

    def _write(self, data: bytes, fmt: str) -> str:
        directory = self.config.directory
        temp_path = ""
        try:
            os.makedirs(directory, exist_ok=True)
            self._cleanup(directory)
            name = "%d-%d.%s" % (int(time.time() * 1000), os.getpid(), fmt)
            handle, temp_path = tempfile.mkstemp(dir=directory, suffix=".%s.part" % fmt)
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
            os.replace(temp_path, os.path.join(directory, name))
            temp_path = ""
            return "%s/%s" % (self.config.url_base, name)
        except OSError as error:
            raise WorkerError(
                "artifact_write_failed", "cannot persist artifact: %s" % type(error).__name__
            )
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    def _cleanup(self, directory: str) -> None:
        deadline = time.time() - self.config.ttl_seconds
        try:
            entries = os.listdir(directory)
        except OSError:
            return
        for entry in entries:
            path = os.path.join(directory, entry)
            try:
                if os.path.getmtime(path) < deadline:
                    os.unlink(path)
            except OSError:
                continue


def build_envelope(
    *,
    worker: str,
    version: str,
    model: str,
    output: Any,
    payload: Dict[str, str],
    generation_seconds: float,
    seed: Optional[int],
    request_id: str,
) -> Dict[str, Any]:
    """Единый ответ Worker'а: артефакт + метаданные из заголовка файла."""
    envelope: Dict[str, Any] = {
        "format": output.format,
        "mime": output.mime,
        "bytes": len(output.artifact),
        "model": model,
        "worker": worker,
        "worker_version": version,
        "generation_seconds": round(generation_seconds, 3),
        "request_id": request_id,
    }
    if seed is not None:
        envelope["seed"] = seed
    envelope.update(payload)
    envelope.update(output.meta)
    return envelope
