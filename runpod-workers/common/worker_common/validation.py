"""Хелперы валидации входа. Одинаковые правила для всех Worker'ов."""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any, Dict, Iterable, Mapping, Optional

from .errors import WorkerError

_REQUEST_ID = re.compile(r"[^A-Za-z0-9_-]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MAX_SEED = 2_147_483_647


def as_mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise WorkerError("invalid_request", "job input must be a JSON object")
    return value


def require_text(value: Any, field: str, max_chars: int, code: str = "invalid_text") -> str:
    if not isinstance(value, str):
        raise WorkerError(code, "%s must be a string" % field)
    stripped = value.strip()
    if stripped == "":
        raise WorkerError(code, "%s must not be empty" % field)
    if len(stripped) > max_chars:
        raise WorkerError(code, "%s has %d characters, limit is %d" % (field, len(stripped), max_chars))
    if _CONTROL.search(stripped):
        raise WorkerError(code, "%s contains control characters" % field)
    return stripped


def optional_text(value: Any, field: str, max_chars: int, code: str = "invalid_parameter") -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise WorkerError(code, "%s must be a string" % field)
    stripped = value.strip()
    if len(stripped) > max_chars:
        raise WorkerError(code, "%s has %d characters, limit is %d" % (field, len(stripped), max_chars))
    if _CONTROL.search(stripped):
        raise WorkerError(code, "%s contains control characters" % field)
    return stripped


def bounded_int(
    value: Any,
    field: str,
    default: int,
    minimum: int,
    maximum: int,
    code: str = "invalid_parameter",
) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerError(code, "%s must be an integer" % field)
    number = int(value)
    if number < minimum or number > maximum:
        raise WorkerError(code, "%s must be between %d and %d" % (field, minimum, maximum))
    return number


def bounded_float(
    value: Any,
    field: str,
    default: float,
    minimum: float,
    maximum: float,
    code: str = "invalid_parameter",
) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerError(code, "%s must be a number" % field)
    number = float(value)
    if number < minimum or number > maximum:
        raise WorkerError(code, "%s must be between %s and %s" % (field, minimum, maximum))
    return number


def boolean(value: Any, field: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise WorkerError("invalid_parameter", "%s must be a boolean" % field)
    return value


def choice(value: Any, field: str, allowed: Iterable[str], default: str) -> str:
    options = tuple(allowed)
    if value is None:
        return default
    if not isinstance(value, str) or value.strip().lower() not in options:
        raise WorkerError(
            "invalid_parameter", "%s must be one of %s" % (field, ", ".join(options))
        )
    return value.strip().lower()


def seed(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerError("invalid_parameter", "seed must be an integer")
    number = int(value)
    if number < 0 or number > MAX_SEED:
        raise WorkerError("invalid_parameter", "seed must be between 0 and %d" % MAX_SEED)
    return number


def request_id(value: Any) -> str:
    if value is None:
        return "unknown"
    if not isinstance(value, str):
        raise WorkerError("invalid_request", "request_id must be a string")
    cleaned = _REQUEST_ID.sub("-", value.strip())[:64]
    return cleaned or "unknown"


def decode_base64(value: Any, field: str, max_bytes: int, code: str) -> bytes:
    if not isinstance(value, str) or value.strip() == "":
        raise WorkerError(code, "%s must be a base64 string" % field)
    encoded = value.strip()
    if encoded.startswith("data:"):
        _, _, encoded = encoded.partition(",")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise WorkerError(code, "%s is not valid base64" % field)
    if not data:
        raise WorkerError(code, "%s decoded to zero bytes" % field)
    if len(data) > max_bytes:
        raise WorkerError(code, "%s is %d bytes, limit is %d" % (field, len(data), max_bytes))
    return data


def dimensions(width: int, height: int, step: int, max_side: int, code: str = "invalid_parameter") -> Dict[str, int]:
    if width % step != 0 or height % step != 0:
        raise WorkerError(code, "width and height must be multiples of %d" % step)
    if width > max_side or height > max_side:
        raise WorkerError(code, "width and height must not exceed %d" % max_side)
    if width * height > max_side * max_side:
        raise WorkerError(code, "image area is too large")
    return {"width": width, "height": height}
