"""Общий сервис Worker'а: health, валидация, бюджет времени, ошибки, упаковка вывода.

Ни один Worker не дублирует этот код: он получает адаптер модели, функцию
валидации входа и `ArtifactStore`. Транспорт (RunPod API, отмена задач, стоимость)
живёт только на стороне приложения в `src/runpod/runpod.client.ts`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from .envelope import ArtifactStore, build_envelope
from .errors import WorkerError
from .logging_utils import get_logger, sanitize


@dataclass
class InferenceOutput:
    """Результат модели: байты артефакта + метаданные, прочитанные из самого файла."""

    artifact: bytes
    format: str
    mime: str
    meta: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    generation_seconds: Optional[float] = None


class Deadline:
    """Бюджет времени одной задачи; адаптер обязан проверять его внутри цикла."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._started = clock()
        self._seconds = max(0.0, float(seconds))

    def elapsed(self) -> float:
        return self._clock() - self._started

    def expired(self) -> bool:
        return self.elapsed() > self._seconds

    def check(self, stage: str) -> None:
        if self.expired():
            raise WorkerError(
                "job_timeout",
                "%s exceeded %.0fs budget" % (stage, self._seconds),
            )

    @property
    def seconds(self) -> float:
        return self._seconds


class Adapter:
    """Интерфейс модели: ленивая загрузка + один инференс."""

    name = "base"

    def load(self) -> None:
        raise NotImplementedError

    def is_loaded(self) -> bool:
        return False

    def infer(self, request: Dict[str, Any], deadline: Deadline) -> InferenceOutput:
        raise NotImplementedError

    def close(self) -> None:
        return None


def is_health_event(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    payload = event.get("input") if isinstance(event.get("input"), dict) else {}
    if event.get("health") is True or payload.get("health") is True:
        return True
    action = payload.get("action") or event.get("action")
    return isinstance(action, str) and action.strip().lower() in ("health", "healthcheck", "ready")


class Service:
    def __init__(
        self,
        *,
        name: str,
        version: str,
        model: str,
        adapter: Adapter,
        store: ArtifactStore,
        validate: Callable[[Any], Dict[str, Any]],
        describe: Callable[[], Dict[str, Any]],
        max_job_seconds: float,
        verify: Optional[Callable[[InferenceOutput], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.version = version
        self.model = model
        self.adapter = adapter
        self.store = store
        self._validate = validate
        self._describe = describe
        self._verify = verify
        self.max_job_seconds = max_job_seconds
        self._clock = clock
        self._ready_at: Optional[float] = None
        self._jobs = 0
        self.logger = get_logger(name)

    def warmup(self) -> None:
        if not self.adapter.is_loaded():
            self.adapter.load()
        self._ready_at = self._clock()
        self.logger.info("worker_ready model=%s version=%s", self.model, self.version)

    def close(self) -> None:
        self.adapter.close()

    def health(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ok": True,
            "service": self.name,
            "version": self.version,
            "status": "ready" if self.adapter.is_loaded() else "loading",
            "ready": self.adapter.is_loaded(),
            "jobs_handled": self._jobs,
            "model": self.model,
            "max_job_seconds": self.max_job_seconds,
            "uptime_seconds": round(self._clock() - self._ready_at, 3) if self._ready_at else 0,
        }
        payload.update(self._describe())
        return payload

    def handle(self, event: Any) -> Dict[str, Any]:
        if is_health_event(event):
            return self.health()
        try:
            return self._run(event)
        except WorkerError as error:
            message = sanitize(error.message)
            self.logger.warning("job_failed code=%s message=%s", error.code, message)
            raise RuntimeError("%s: %s" % (error.code, message))
        except Exception as error:  # noqa: BLE001
            self.logger.error("job_crashed error=%s", sanitize(repr(error))[:500])
            raise RuntimeError("generation_failed: unexpected worker error")

    def _run(self, event: Any) -> Dict[str, Any]:
        payload = event.get("input") if isinstance(event, dict) and "input" in event else event
        request = self._validate(payload)
        # Бюджет стартует ДО загрузки весов: cold start и генерация тратят одно окно
        # времени. Иначе Worker может пережить платформенный Execution Timeout и быть
        # убит без внятной ошибки (внутренний лимит обязан быть меньше платформенного).
        deadline = Deadline(self.max_job_seconds, self._clock)
        if not self.adapter.is_loaded():
            self.adapter.load()
            # Загрузка не умеет прерываться посередине, поэтому проверка — после неё.
            deadline.check("model_load")

        started_infer = self._clock()
        output = self.adapter.infer(request, deadline)
        infer_seconds = self._clock() - started_infer
        # Проверка артефакта не доверяется адаптеру: битый/пустой файл не должен
        # попасть ни в хранилище, ни в ответ, даже если модель вернула «успех».
        if self._verify is not None:
            self._verify(output)
        self._check_resolution(request, output)
        generation_seconds = output.generation_seconds
        if generation_seconds is None:
            # Замер самого сервиса: не включает загрузку модели и валидацию.
            generation_seconds = infer_seconds

        stored = self.store.store(output.artifact, output.format)
        request_id = str(request.get("request_id", "unknown"))
        envelope = build_envelope(
            worker=self.name,
            version=self.version,
            model=self.model,
            output=output,
            payload=stored,
            generation_seconds=generation_seconds,
            seed=output.seed if output.seed is not None else request.get("seed"),
            request_id=request_id,
        )
        self._log_completion(request_id, output, generation_seconds)
        return envelope

    def _check_resolution(self, request: Dict[str, Any], output: InferenceOutput) -> None:
        """Размеры артефакта обязаны совпадать с запрошенными: приложение сверяет их с target."""
        code = "invalid_video" if output.format == "mp4" else "invalid_image"
        for axis in ("width", "height"):
            expected = request.get(axis)
            actual = output.meta.get(axis)
            if isinstance(expected, int) and isinstance(actual, int) and expected != actual:
                raise WorkerError(
                    code,
                    "generated %s is %d, requested %d" % (axis, actual, expected),
                )

    def _log_completion(self, request_id: str, output: InferenceOutput, generation_seconds: float) -> None:
        self._jobs += 1
        self.logger.info(
            "job_completed request_id=%s format=%s bytes=%d generation_seconds=%.2f",
            request_id,
            output.format,
            len(output.artifact),
            generation_seconds,
        )
