"""Адаптеры ACE-Step.

Реальный API (`ACE-Step/ACE-Step-v1-3.5B`, Apache-2.0) из исходников пакета
`acestep/pipeline_ace_step.py`:

    from acestep.pipeline_ace_step import ACEStepPipeline
    pipe = ACEStepPipeline(checkpoint_dir="/app/checkpoints", device_id=0,
                           dtype="bfloat16", torch_compile=False, cpu_offload=False,
                           quantized=False, overlapped_decode=False)
    paths = pipe(format="wav", audio_duration=60.0, prompt="...", lyrics="[verse]...",
                 infer_step=60, guidance_scale=15.0, scheduler_type="euler",
                 cfg_type="apg", omega_scale=10.0, manual_seeds=[42],
                 save_path="/tmp/out.wav")     # → список путей к сохранённым wav

`checkpoint_dir` обязан содержать music_dcae_f8c8, music_vocoder,
ace_step_transformer, umt5-base — ровно так выглядит HF-репозиторий модели.
"""

from __future__ import annotations

import io
import os
import tempfile
import time
from array import array
from typing import Any, Dict, List, Optional

from worker_common.errors import WorkerError
from worker_common.logging_utils import get_logger, sanitize
from worker_common.media import probe_wav
from worker_common.service import Adapter, Deadline, InferenceOutput

from .config import MusicConfig
from . import diagnostics

logger = get_logger("ace-step")


class MockMusicAdapter(Adapter):
    """Детерминированный WAV нужной длительности: контракт без GPU и весов."""

    name = "mock"

    def __init__(self, config: MusicConfig) -> None:
        self.config = config
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded

    def infer(self, request: Dict[str, Any], deadline: Deadline) -> InferenceOutput:
        sample_rate = self.config.sample_rate
        frames = int(round(request["duration_seconds"] * sample_rate))
        pcm = array("h", bytes(2 * frames))
        # Короткий тон в начале, чтобы файл не был «пустой тишиной» для проверок.
        burst = min(frames, sample_rate // 10)
        for index in range(burst):
            pcm[index] = 6000 if index % 2 == 0 else -6000
        data = _wav_bytes(pcm, sample_rate)
        meta = probe_wav(data)
        return InferenceOutput(
            artifact=data,
            format="wav",
            mime="audio/wav",
            meta=meta,
            seed=request.get("seed"),
            generation_seconds=deadline.elapsed(),
        )


def _wav_bytes(pcm: "array[int]", sample_rate: int) -> bytes:
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(int(sample_rate))
        writer.writeframes(pcm.tobytes())
    return buffer.getvalue()


class AceStepAdapter(Adapter):
    name = "ace-step"

    def __init__(self, config: MusicConfig) -> None:
        self.config = config
        self._pipe: Optional[object] = None
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return
        started = time.monotonic()
        try:
            from acestep.pipeline_ace_step import ACEStepPipeline
        except ImportError as error:
            raise WorkerError(
                "model_load_failed",
                "acestep package is not installed: %s" % type(error).__name__,
            )

        missing = [
            name
            for name in ("music_dcae_f8c8", "music_vocoder", "ace_step_transformer", "umt5-base")
            if not os.path.isdir(os.path.join(self.config.checkpoint_dir, name))
        ]
        if missing:
            raise WorkerError(
                "model_load_failed",
                "checkpoint_dir has no %s subdirectories" % ",".join(missing),
            )

        try:
            pipe = ACEStepPipeline(
                checkpoint_dir=self.config.checkpoint_dir,
                device_id=self.config.device_id,
                dtype=self.config.dtype,
                torch_compile=self.config.torch_compile,
                cpu_offload=self.config.cpu_offload,
                quantized=self.config.quantized,
                overlapped_decode=self.config.overlapped_decode,
            )
        except Exception as error:  # noqa: BLE001
            raise WorkerError(
                "model_load_failed",
                "cannot load %s: %s" % (self.config.model_id, sanitize(repr(error))[:300]),
            )

        self._pipe = pipe
        self._loaded = True
        logger.info(
            "model_loaded model=%s dtype=%s load_seconds=%.1f",
            self.config.model_id,
            self.config.dtype,
            time.monotonic() - started,
        )

    def infer(self, request: Dict[str, Any], deadline: Deadline) -> InferenceOutput:
        if not self._loaded or self._pipe is None:
            raise WorkerError("model_load_failed", "model is not loaded")
        # Один вызов пайплайна: прерывать его внутри нельзя, поэтому бюджет проверяется
        # до старта, а жёсткий предел задаёт Execution Timeout эндпоинта.
        deadline.check("music generation")

        seed = request.get("seed")
        # Бюджет задачи включает загрузку модели: время генерации меряется отдельно.
        started_generation = time.monotonic()
        # G9.80: тишина в WAV при формально успешной задаче. Декодер оборачивается,
        # чтобы видеть латенты на входе, а уровень готового файла измеряется ниже.
        collector = diagnostics.Collector()
        collector.fact("versions", diagnostics.versions())
        diagnostics.set_decoder_dtype(request.get("dcae_dtype") or None)
        diagnostics.instrument(self._pipe, collector)
        collector.attach()
        try:
            with tempfile.TemporaryDirectory(prefix="ace-step-") as directory:
                target = os.path.join(directory, "music.wav")
                produced = self._pipe(
                    format="wav",
                    audio_duration=request["duration_seconds"],
                    prompt=request["prompt"],
                    lyrics=request["lyrics"],
                    infer_step=request["infer_step"],
                    guidance_scale=request["guidance_scale"],
                    scheduler_type=self.config.scheduler_type,
                    cfg_type=self.config.cfg_type,
                    omega_scale=self.config.omega_scale,
                    manual_seeds=[seed] if seed is not None else None,
                    save_path=target,
                )
                data = _read_first(produced, target)
        except WorkerError:
            raise
        except Exception as error:  # noqa: BLE001
            if type(error).__name__ == "OutOfMemoryError":
                raise WorkerError("generation_failed", "GPU is out of memory for music generation")
            raise WorkerError("generation_failed", sanitize(repr(error))[:300])
        finally:
            collector.detach()

        normalized = _to_pcm16(data)
        meta = probe_wav(normalized)
        peak = diagnostics.wav_peak(normalized)
        if peak is not None:
            meta["peak_level"] = round(peak, 6)
            if peak < diagnostics.MIN_PEAK_LEVEL:
                # Fail-closed: заголовок валиден, но звука нет — это сломанная
                # генерация, а не «тихая музыка». В сообщении — версии, латенты и логи.
                message = "silent audio peak=%.6f %s" % (peak, collector.failure_text())
                logger.error("generation_silent %s", message[:500])
                raise WorkerError("generation_failed", sanitize(message)[:700])
        meta["diagnostics"] = collector.summary()
        return InferenceOutput(
            artifact=normalized,
            format="wav",
            mime="audio/wav",
            meta=meta,
            seed=seed,
            generation_seconds=time.monotonic() - started_generation,
        )

    def close(self) -> None:
        self._pipe = None
        self._loaded = False


def _read_first(produced: Any, fallback: str) -> bytes:
    paths: List[str] = []
    if isinstance(produced, str):
        paths = [produced]
    elif isinstance(produced, (list, tuple)):
        paths = [str(item) for item in produced if isinstance(item, (str, os.PathLike))]
    candidates = paths or [fallback]
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                return handle.read()
    raise WorkerError("generation_failed", "pipeline produced no audio file")


def _to_pcm16(data: bytes) -> bytes:
    """Приложение работает с WAV; torchaudio может сохранить float32 — приводим к PCM16."""
    meta = probe_wav(data)
    if meta["bits"] == 16:
        return data
    try:
        import soundfile as sf
    except ImportError:
        raise WorkerError("generation_failed", "soundfile is required to normalize the WAV")
    samples, rate = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
    buffer = io.BytesIO()
    sf.write(buffer, samples, int(rate), format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def create_adapter(config: MusicConfig) -> Adapter:
    if config.backend == "mock":
        return MockMusicAdapter(config)
    return AceStepAdapter(config)

