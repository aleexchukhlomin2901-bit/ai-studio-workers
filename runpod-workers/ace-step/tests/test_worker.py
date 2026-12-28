"""Тесты Worker'а ACE-Step на mock-модели (без GPU и весов).

Запуск: cd runpod-workers/ace-step && python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
WORKERS = ROOT.parent
for path in (str(WORKERS / "common"), str(ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from worker import VERSION, build_service, validate  # noqa: E402
from worker.backends import MockMusicAdapter  # noqa: E402
from worker.config import MusicConfig, build_config  # noqa: E402
from worker_common.errors import WorkerError  # noqa: E402
from worker_common.media import probe_wav  # noqa: E402
from worker_common.service import Adapter, Deadline, InferenceOutput  # noqa: E402

BASE_ENV = {
    "WORKER_BACKEND": "mock",
    "ALLOW_MOCK_BACKEND": "1",
    "WORKER_SKIP_WARMUP": "1",
    "WORKER_DEFAULT_DURATION": "5",
}


def make_config(**overrides: Any) -> MusicConfig:
    env = dict(BASE_ENV)
    for key, value in overrides.items():
        env[key] = str(value)
    return build_config(env)


def make_service(config: Optional[MusicConfig] = None, adapter: Optional[Adapter] = None, clock=None):
    cfg = config or make_config()
    kwargs = {"clock": clock} if clock is not None else {}
    return build_service(cfg, adapter=adapter, **kwargs)


def payload(**overrides: Any) -> Dict[str, Any]:
    data = {
        "prompt": "cinematic orchestral, low brass, slow build, ancient Rome",
        "instrumental": True,
        "duration_seconds": 5,
        "seed": 11,
        "request_id": "music-1",
    }
    data.update(overrides)
    return {"input": data}


class FakeClock:
    def __init__(self, steps: List[float]) -> None:
        self.steps = steps
        self.index = 0

    def __call__(self) -> float:
        value = self.steps[min(self.index, len(self.steps) - 1)]
        self.index += 1
        return value


class CountingAdapter(Adapter):
    name = "counting"

    def __init__(self) -> None:
        self.calls = 0
        self._loaded = False

    def load(self) -> None:
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded

    def infer(self, request: Dict[str, Any], deadline: Deadline) -> InferenceOutput:
        self.calls += 1
        raise WorkerError("generation_failed", "boom")


class HealthAndOutputTests(unittest.TestCase):
    def test_01_health(self) -> None:
        health = make_service().health()
        self.assertTrue(health["ok"])
        self.assertEqual(health["service"], "ace-step-runpod-worker")
        self.assertEqual(health["model"], "ACE-Step/ACE-Step-v1-3.5B")
        self.assertEqual(health["sample_rate"], 48000)
        self.assertEqual(health["version"], VERSION)
        self.assertNotIn("RUNPOD_API_KEY", json.dumps(health))

    def test_10_success_envelope_is_pcm16_wav(self) -> None:
        result = make_service().handle(payload())
        for key in ("artifact_base64", "format", "mime", "sample_rate", "channels", "duration_seconds", "seed", "model", "worker"):
            self.assertIn(key, result)
        self.assertEqual(result["format"], "wav")
        self.assertEqual(result["mime"], "audio/wav")
        self.assertEqual(result["sample_rate"], 48000)
        self.assertEqual(result["channels"], 1)
        self.assertAlmostEqual(result["duration_seconds"], 5.0, places=3)

        data = base64.b64decode(result["artifact_base64"])
        meta = probe_wav(data)
        self.assertEqual(meta["bits"], 16)
        self.assertEqual(meta["sample_rate"], 48000)
        self.assertAlmostEqual(meta["duration_seconds"], result["duration_seconds"], places=6)
        self.assertEqual(result["bytes"], len(data))

    def test_11_artifact_mode(self) -> None:
        directory = tempfile.mkdtemp(prefix="ace-step-")
        config = make_config(
            WORKER_OUTPUT_MODE="artifact",
            WORKER_ARTIFACT_URL_BASE="https://cdn.example/music",
            WORKER_ARTIFACT_DIR=directory,
        )
        result = make_service(config).handle(payload())
        self.assertNotIn("artifact_base64", result)
        name = result["artifact_url"].rsplit("/", 1)[-1]
        self.assertTrue(os.path.exists(os.path.join(directory, name)))
        self.assertTrue(name.endswith(".wav"))

    def test_12_instrumental_ignores_lyrics(self) -> None:
        request = validate(
            {"prompt": "lofi beat", "instrumental": True, "lyrics": "[verse] text"}, make_config()
        )
        self.assertEqual(request["lyrics"], "")
        request = validate(
            {"prompt": "lofi beat", "instrumental": False, "lyrics": "[verse] text"}, make_config()
        )
        self.assertEqual(request["lyrics"], "[verse] text")


class ValidationTests(unittest.TestCase):
    def test_20_invalid_inputs_return_stable_codes(self) -> None:
        service = make_service()
        cases = [
            ({"prompt": None}, "invalid_text"),
            ({"prompt": ""}, "invalid_text"),
            ({"prompt": "x" * 1001}, "invalid_text"),
            ({"duration_seconds": 1}, "invalid_parameter"),
            ({"duration_seconds": 500}, "invalid_parameter"),
            ({"infer_step": 2}, "invalid_parameter"),
            ({"infer_step": 500}, "invalid_parameter"),
            ({"guidance_scale": 0.5}, "invalid_parameter"),
            ({"instrumental": "yes"}, "invalid_parameter"),
            ({"model": "ACE-Step/other"}, "model_mismatch"),
        ]
        for overrides, expected in cases:
            with self.subTest(case=overrides, expected=expected):
                with self.assertRaises(RuntimeError) as context:
                    service.handle(payload(**overrides))
                self.assertTrue(
                    str(context.exception).startswith(expected + ":"),
                    "получено: %s" % context.exception,
                )

    def test_21_lyrics_limit_only_when_vocal(self) -> None:
        with self.assertRaises(RuntimeError) as context:
            make_service().handle(payload(instrumental=False, lyrics="x" * 4001))
        self.assertTrue(str(context.exception).startswith("invalid_parameter:"))

    def test_22_defaults_match_repository(self) -> None:
        request = validate({"prompt": "x", "duration_seconds": 5}, make_config())
        self.assertEqual(request["infer_step"], 60)
        self.assertEqual(request["guidance_scale"], 15.0)
        self.assertTrue(request["instrumental"])


class ErrorTests(unittest.TestCase):
    def test_30_rejected_job_never_reaches_the_model(self) -> None:
        adapter = CountingAdapter()
        service = make_service(adapter=adapter)
        with self.assertRaises(RuntimeError):
            service.handle(payload(duration_seconds=1))
        self.assertEqual(adapter.calls, 0)

    def test_31_no_automatic_retry(self) -> None:
        adapter = CountingAdapter()
        service = make_service(adapter=adapter)
        with self.assertRaises(RuntimeError):
            service.handle(payload())
        self.assertEqual(adapter.calls, 1)

    def test_32_secrets_are_not_leaked(self) -> None:
        secret = "rpa_supersecretvalue123"
        os.environ["RUNPOD_API_KEY"] = secret

        class Leaky(MockMusicAdapter):
            def infer(self, request, deadline):  # type: ignore[override]
                raise WorkerError("generation_failed", "torch failed %s hf_zzzzzzzzzzzz" % secret)

        try:
            service = make_service(adapter=Leaky(make_config()))
            with self.assertRaises(RuntimeError) as context:
                service.handle(payload())
            message = str(context.exception)
            self.assertNotIn(secret, message)
            self.assertNotIn("hf_zzzzzzzzzzzz", message)
        finally:
            os.environ.pop("RUNPOD_API_KEY", None)


class CostGuardTests(unittest.TestCase):
    def test_40_deadline_stops_before_generation(self) -> None:
        class Slow(MockMusicAdapter):
            def infer(self, request, deadline):  # type: ignore[override]
                deadline.check("music generation")
                return super().infer(request, deadline)

        clock = FakeClock([0.0, 500.0, 500.0])
        config = make_config(WORKER_MAX_JOB_SECONDS="300")
        service = make_service(config, adapter=Slow(config), clock=clock)
        with self.assertRaises(RuntimeError) as context:
            service.handle(payload())
        self.assertTrue(str(context.exception).startswith("job_timeout:"))

    def test_41_mock_backend_requires_explicit_flag(self) -> None:
        with self.assertRaises(WorkerError) as context:
            build_config({"WORKER_BACKEND": "mock"})
        self.assertEqual(context.exception.code, "backend_misconfigured")

    def test_42_checkpoint_layout_is_required(self) -> None:
        from worker.backends import AceStepAdapter

        config = make_config(WORKER_BACKEND="ace-step", WORKER_CHECKPOINT_DIR="/nonexistent-ckpt")
        adapter = AceStepAdapter(config)
        with self.assertRaises(WorkerError) as context:
            adapter.load()
        self.assertEqual(context.exception.code, "model_load_failed")


if __name__ == "__main__":
    unittest.main()
