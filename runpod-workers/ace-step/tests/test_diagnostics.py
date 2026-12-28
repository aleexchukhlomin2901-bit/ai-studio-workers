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


if __name__ == "__main__":
    unittest.main()
