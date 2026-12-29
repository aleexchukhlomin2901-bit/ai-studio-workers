"""Диагностика генерации: версии стека, логи модели и пиковый уровень звука.

Зачем это нужно (G9.80): ACE-Step может вернуть технически валидный WAV
(правильный заголовок, длительность, размер), внутри которого тишина —
декодер получает нулевые латенты или модель «схлопывается» из-за несовместимой
версии diffusers. Приложение такие файлы принимало: проверялся только заголовок.

Поэтому Worker сам измеряет пиковый уровень (peak) и падает, если звука нет,
а в сообщение об ошибке кладёт компактную сводку: версии библиотек, статистику
латентов на входе декодера и последние строки логов модели.
"""

from __future__ import annotations

import logging
import struct
from typing import Any, Dict, List, Optional

MAX_LINES = 40
MAX_LINE_CHARS = 160
# -54 dBFS: честная музыка (даже тихий эмбиент) пикует заметно выше,
# а «нулевой» выход модели лежит около -90 dBFS (1 отсчёт PCM16).
MIN_PEAK_LEVEL = 0.002

# Коллектор текущей задачи: хук декодера патчится на классе (один раз за процесс),
# а факты складывает в тот Collector, который обслуживает выполняющуюся задачу.
_ACTIVE: Optional["Collector"] = None

# Экспериментальный переключатель точности декодера: bf16-VAE ACE-Step на части GPU
# отдаёт почти нулевой звук. None — «как в пайплайне».
_FORCE_DTYPE: Optional[str] = None

_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def set_decoder_dtype(name: Optional[str]) -> None:
    """Задаёт точность декодера для текущей задачи (None — не вмешиваться)."""
    global _FORCE_DTYPE
    key = (name or "").strip().lower()
    _FORCE_DTYPE = _DTYPES.get(key)


def _torch_dtype(name: str) -> Any:
    try:
        import torch

        return getattr(torch, name)
    except Exception:  # noqa: BLE001 - без torch хука и не будет
        return None


class Collector:
    """Собирает факты и логи одной генерации; ставится и снимается на время инференса."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.facts: Dict[str, Any] = {}
        self._handler: Optional[logging.Handler] = None
        self._sink_id: Optional[int] = None

    def note(self, text: Any) -> None:
        line = " ".join(str(text).split())[:MAX_LINE_CHARS]
        if line and len(self.lines) < MAX_LINES:
            self.lines.append(line)

    def fact(self, key: str, value: Any) -> None:
        self.facts[key] = value

    def attach(self) -> None:
        collector = self

        class _Handler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                try:
                    collector.note("%s %s: %s" % (record.levelname, record.name, record.getMessage()))
                except Exception:  # noqa: BLE001 - диагностика не должна ломать генерацию
                    pass

        handler = _Handler(level=logging.INFO)
        logging.getLogger().addHandler(handler)
        self._handler = handler
        try:
            from loguru import logger as loguru_logger

            self._sink_id = loguru_logger.add(
                lambda message: collector.note(message),
                level="INFO",
                format="{level} {message}",
            )
        except Exception:  # noqa: BLE001 - loguru необязателен
            self._sink_id = None

    def detach(self) -> None:
        if self._handler is not None:
            logging.getLogger().removeHandler(self._handler)
            self._handler = None
        if self._sink_id is not None:
            try:
                from loguru import logger as loguru_logger

                loguru_logger.remove(self._sink_id)
            except Exception:  # noqa: BLE001
                pass
            self._sink_id = None

    def summary(self, limit: int = 12) -> Dict[str, Any]:
        payload = dict(self.facts)
        payload["log_tail"] = self.lines[-limit:]
        return payload

    def failure_text(self, limit: int = 2) -> str:
        """Компактная строка для сообщения об ошибке (RunPod обрезает длинные ответы)."""
        parts: List[str] = []
        versions = self.facts.get("versions")
        if isinstance(versions, dict):
            parts.append(
                " ".join(
                    "%s=%s" % (name, versions.get(name, "?"))
                    for name in ("torch", "diffusers", "transformers")
                )
            )
        # Латентовые факты идут ДО логов: при обрезке ответа именно они решают,
        # где потерялся сигнал — в диффузии или в декодере.
        for name in ("latents", "decode", "latents_overlap", "decode_overlap"):
            value = self.facts.get(name)
            if value:
                parts.append("%s[%s]" % (name, value))
        if self.lines:
            head = self.lines[:1]
            tail = self.lines[-limit:]
            parts.append("| " + " // ".join(head + tail))
        return " ".join(parts)[:700]


def versions() -> Dict[str, str]:
    """Версии участников пайплайна: рассинхрон здесь чаще всего и «глушит» модель."""
    result: Dict[str, str] = {}
    for name in ("torch", "diffusers", "transformers", "numpy", "soundfile", "acestep"):
        try:
            module = __import__(name)
            result[name] = str(getattr(module, "__version__", "?"))
        except Exception:  # noqa: BLE001 - отсутствующий модуль тоже факт
            result[name] = "missing"
    return result


def wav_peak(data: bytes) -> Optional[float]:
    """Пиковый уровень PCM16 в долях полной шкалы (0..1); None, если формат не PCM16."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    index = 12
    bits = 0
    payload = b""
    while index + 8 <= len(data):
        chunk_id = data[index : index + 4]
        size = struct.unpack("<I", data[index + 4 : index + 8])[0]
        body = data[index + 8 : index + 8 + size]
        if chunk_id == b"fmt " and len(body) >= 16:
            bits = struct.unpack("<HHIIHH", body[:16])[5]
        elif chunk_id == b"data":
            payload = body
            break
        index += 8 + size + (size % 2)
    if bits != 16 or not payload:
        return None
    peak = 0
    for (value,) in struct.iter_unpack("<h", payload[: len(payload) // 2 * 2]):
        magnitude = -value if value < 0 else value
        if magnitude > peak:
            peak = magnitude
            if peak >= 32767:
                break
    return peak / 32768.0


def describe(values: Any) -> str:
    """Краткая сводка по тензору/массиву/списку: |max|, dtype, shape."""
    candidate = values
    for _ in range(3):
        if isinstance(candidate, (list, tuple)):
            if not candidate:
                return "empty"
            candidate = candidate[-1]
        else:
            break
    shape = getattr(candidate, "shape", None)
    dtype = getattr(candidate, "dtype", None)
    absolute = getattr(candidate, "abs", None)
    if callable(absolute) and shape is not None:
        try:
            tensor = absolute()
            return "max=%.6f dtype=%s shape=%s" % (
                float(tensor.max()),
                dtype,
                tuple(int(item) for item in shape),
            )
        except Exception:  # noqa: BLE001
            return "unreadable"
    maximum = getattr(candidate, "max", None)
    if callable(maximum) and shape is not None:
        try:
            return "max=%.6f dtype=%s shape=%s" % (
                float(maximum()),
                dtype,
                tuple(int(item) for item in shape),
            )
        except Exception:  # noqa: BLE001
            return "unreadable"
    return type(candidate).__name__


def _decoder_class(pipe: Any) -> Any:
    """Класс декодера даже до загрузки весов: ACE-Step создаёт `music_dcae` лениво."""
    dcae = getattr(pipe, "music_dcae", None)
    if dcae is not None:
        return type(dcae)
    try:
        from acestep.music_dcae.music_dcae_pipeline import MusicDCAE

        return MusicDCAE
    except Exception:  # noqa: BLE001 - пакет может быть ещё не импортирован
        return None


def instrument(pipe: Any, collector: Collector) -> None:
    """Оборачивает декодер, чтобы видеть латенты на входе и звук на выходе.

    Так видно, где именно теряется сигнал: латенты уже нулевые (диффузия) или
    латенты нормальные, а декодер отдаёт тишину (VAE/вокодер).

    Патчится КЛАСС: ACE-Step грузит веса лениво в первом вызове и создаёт
    `pipe.music_dcae` уже внутри генерации, поэтому хук на экземпляре терялся.
    """
    global _ACTIVE
    _ACTIVE = collector
    cls = _decoder_class(pipe)
    if cls is None:
        collector.note("decode hook skipped: decoder class is unknown")
        return
    if getattr(cls, "_acestep_diagnostics", False):
        return
    for name in ("decode", "decode_overlap"):
        original = getattr(cls, name, None)
        if not callable(original):
            continue

        def wrapped(*args: Any, _original=original, _name=name, **kwargs: Any) -> Any:
            # Патчится класс, поэтому args[0] — сам декодер, а латенты идут вторым.
            module = args[0] if args else None
            latents = args[1] if len(args) > 1 else kwargs.get("latents")
            current = _ACTIVE
            forced = _FORCE_DTYPE
            if forced is not None and module is not None and hasattr(module, "to"):
                dtype = _torch_dtype(forced)
                if dtype is not None:
                    try:
                        module.to(dtype)
                        if hasattr(latents, "to"):
                            latents = latents.to(dtype)
                            args = (module, latents) + tuple(args[2:])
                        if current is not None:
                            current.fact("decoder_forced_dtype", forced)
                    except Exception as error:  # noqa: BLE001
                        if current is not None:
                            current.note("decoder dtype switch failed: %s" % type(error).__name__)
            if current is not None:
                current.fact("%s_input" % _name, describe(latents))
                current.fact(
                    "decoder_dtype",
                    "latents=%s sr=%s"
                    % (
                        getattr(latents, "dtype", "?"),
                        kwargs.get("sr"),
                    ),
                )
            produced = _original(*args, **kwargs)
            if current is not None:
                current.fact("latents" if _name == "decode" else "latents_overlap", describe(latents))
                current.fact("decode" if _name == "decode" else "decode_overlap", describe(produced))
            return produced

        setattr(cls, name, wrapped)
    setattr(cls, "_acestep_diagnostics", True)
    collector.note("decode hook installed on %s" % getattr(cls, "__name__", cls))
