"""Тесты диагностики: пиковый уровень WAV и сбор логов модели.

Запуск: cd runpod-workers/ace-step && python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import logging
import struct
import sys
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKERS = ROOT.parent
for path in (str(WORKERS / "common"), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from worker import diagnostics  # noqa: E402


def _wav(amplitude: int, frames: int = 480, rate: int = 48000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"".join(struct.pack("<h", amplitude) for _ in range(frames)))
    return buffer.getvalue()


class WavPeakTest(unittest.TestCase):
    def test_loud_audio_has_high_peak(self) -> None:
        peak = diagnostics.wav_peak(_wav(16000))
        self.assertIsNotNone(peak)
        self.assertGreater(peak or 0.0, diagnostics.MIN_PEAK_LEVEL)

    def test_digital_silence_is_detected(self) -> None:
        peak = diagnostics.wav_peak(_wav(0))
        self.assertEqual(peak, 0.0)

    def test_one_lsb_noise_is_below_threshold(self) -> None:
        # Ровно тот случай, который пришёл из RunPod: ±1 отсчёт PCM16 ≈ -90 dBFS.
        peak = diagnostics.wav_peak(_wav(1))
        self.assertIsNotNone(peak)
        self.assertLess(peak or 1.0, diagnostics.MIN_PEAK_LEVEL)

    def test_rejects_non_wav_bytes(self) -> None:
        self.assertIsNone(diagnostics.wav_peak(b"not a wav file at all" * 4))


class CollectorTest(unittest.TestCase):
    def test_collects_logs_and_facts(self) -> None:
        collector = diagnostics.Collector()
        collector.fact("versions", {"torch": "2.6.0", "diffusers": "0.39.0"})
        collector.attach()
        try:
            logging.getLogger("acestep-test").warning("weights   loaded  with   gaps")
        finally:
            collector.detach()
        summary = collector.summary()
        self.assertEqual(summary["versions"]["diffusers"], "0.39.0")
        self.assertTrue(any("weights loaded with gaps" in line for line in summary["log_tail"]))
        text = collector.failure_text()
        self.assertIn("diffusers=0.39.0", text)

    def test_attach_is_idempotent_for_repeat_jobs(self) -> None:
        collector = diagnostics.Collector()
        collector.attach()
        collector.detach()
        collector.attach()
        collector.detach()
        handler_count = sum(
            1
            for handler in logging.getLogger().handlers
            if type(handler).__name__ == "_Handler"
        )
        self.assertEqual(handler_count, 0)

    def test_describe_handles_plain_objects(self) -> None:
        self.assertEqual(diagnostics.describe([]), "empty")
        self.assertEqual(diagnostics.describe(42), "int")


class VersionsTest(unittest.TestCase):
    def test_reports_known_and_missing_modules(self) -> None:
        result = diagnostics.versions()
        for name in ("torch", "diffusers", "transformers", "numpy", "soundfile", "acestep"):
            self.assertIn(name, result)
            self.assertIsInstance(result[name], str)


class _FakeTensor:
    """Минимальная замена torch.Tensor для проверки describe/instrument без torch."""

    def __init__(self, value: float) -> None:
        self.value = value
        self.dtype = "float32"
        self.shape = (1, 2)

    def abs(self) -> "_FakeTensor":
        return self

    def max(self) -> float:
        return self.value

    def mean(self) -> float:
        return self.value


class _FakeDcae:
    """Декодер-пустышка: возвращает пару (ignored, [тензор]) как MusicDCAE.decode."""

    def decode(self, latents, sr=48_000):  # noqa: ANN001, D401 - duck typing как в ACE-Step
        return None, [_FakeTensor(0.25)]


class _FakePipe:
    def __init__(self) -> None:
        self.music_dcae = _FakeDcae()


class InstrumentTest(unittest.TestCase):
    def test_decode_hook_records_latents_and_output(self) -> None:
        pipe = _FakePipe()
        collector = diagnostics.Collector()
        diagnostics.instrument(pipe, collector)
        pipe.music_dcae.decode(_FakeTensor(0.5), sr=48_000)
        self.assertIn("max=0.500000", collector.facts.get("latents", ""))
        self.assertIn("max=0.250000", collector.facts.get("decode", ""))
        self.assertIn("latents[max=0.500000", collector.failure_text())

    def test_hook_follows_the_current_job(self) -> None:
        # Пайплайн заменяет объект декодера между задачами: факты должны попадать
        # в коллектор той задачи, которая выполняется сейчас.
        first = diagnostics.Collector()
        second = diagnostics.Collector()
        pipe = _FakePipe()
        diagnostics.instrument(pipe, first)
        diagnostics.instrument(pipe, second)
        pipe.music_dcae.decode(_FakeTensor(0.75), sr=48_000)
        self.assertNotIn("latents", first.facts)
        self.assertIn("max=0.750000", second.facts.get("latents", ""))

    def test_missing_decoder_is_reported_not_fatal(self) -> None:
        class _Empty:
            music_dcae = None

        collector = diagnostics.Collector()
        diagnostics.instrument(_Empty(), collector)
        self.assertTrue(any("decode hook skipped" in line for line in collector.lines))


class DecoderDtypeFlagTest(unittest.TestCase):
    """Флаг dcae_dtype — диагностика точности декодера (bf16-VAE даёт тишину)."""

    def setUp(self) -> None:
        from worker import validate
        from worker.config import build_config
        from worker_common.errors import WorkerError

        self.validate = staticmethod(validate).__func__
        self.error = WorkerError
        self.config = build_config({"WORKER_BACKEND": "mock", "ALLOW_MOCK_BACKEND": "1"})

    def test_accepts_float32_and_normalises_case(self) -> None:
        request = self.validate({"prompt": "ambient", "dcae_dtype": "Float32"}, self.config)
        self.assertEqual(request["dcae_dtype"], "float32")

    def test_defaults_to_empty(self) -> None:
        request = self.validate({"prompt": "ambient"}, self.config)
        self.assertEqual(request["dcae_dtype"], "")

    def test_rejects_unknown_dtype(self) -> None:
        with self.assertRaises(self.error):
            self.validate({"prompt": "ambient", "dcae_dtype": "int8"}, self.config)


if __name__ == "__main__":
    unittest.main()
