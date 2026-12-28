#!/usr/bin/env python3
"""RunPod Serverless entrypoint: ACE-Step (text-to-music)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from worker import VERSION, create_service
from worker_common.env import environ
from worker_common.errors import WorkerError
from worker_common.logging_utils import configure_logging, get_logger, sanitize
from worker_common.service import Service

logger = get_logger("ace-step")
_service: Optional[Service] = None


def get_service() -> Service:
    global _service
    if _service is None:
        _service = create_service(environ())
    return _service


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    return get_service().handle(event)


def main() -> int:
    configure_logging("INFO")
    try:
        service = create_service(environ())
    except WorkerError as error:
        logger.error("worker_startup_failed code=%s message=%s", error.code, sanitize(error.message))
        return 1
    except Exception as error:  # noqa: BLE001
        logger.error("worker_startup_crashed error=%s", sanitize(repr(error))[:500])
        return 1

    global _service
    _service = service
    logger.info("worker_started version=%s model=%s", VERSION, service.model)

    try:
        import runpod
    except ImportError:
        logger.error("runpod_sdk_missing: install the runpod package to start the server")
        return 1

    runpod.serverless.start({"handler": service.handle})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
