"""Чтение и проверка медиа-артефактов без внешних библиотек.

Проверяется то, что реально важно приложению: файл — это действительно PNG/WAV/MP4
нужного формата, а метаданные (размеры, частота, длительность) взяты из заголовка,
а не из самоотчёта модели.
"""

from __future__ import annotations

import struct
import zlib
from typing import Dict

from .errors import WorkerError
from .png import verify_png_integrity

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def probe_png(data: bytes) -> Dict[str, int]:
    integrity = verify_png_integrity(data)
    if len(data) < 33:
        raise WorkerError("invalid_image", "PNG is too short")
    if data[12:16] != b"IHDR":
        raise WorkerError("invalid_image", "PNG has no IHDR chunk")
    width, height = struct.unpack(">II", data[16:24])
    bit_depth = data[24]
    color_type = data[25]
    if width <= 0 or height <= 0:
        raise WorkerError("invalid_image", "PNG dimensions are not positive")
    return {
        "width": int(width),
        "height": int(height),
        "bit_depth": bit_depth,
        "color_type": color_type,
        "chunks": integrity["chunks"],
        "idat_bytes": integrity["idat_bytes"],
    }


def probe_jpeg(data: bytes) -> Dict[str, int]:
    if not data.startswith(b"\xff\xd8"):
        raise WorkerError("invalid_image", "artifact is not a JPEG file")
    if b"\xff\xd9" not in data:
        raise WorkerError("invalid_image", "JPEG is not terminated (no EOI marker)")
    index = 2
    while index + 9 < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(">HH", data[index + 5 : index + 9])
            if width <= 0 or height <= 0:
                raise WorkerError("invalid_image", "JPEG dimensions are not positive")
            return {"width": int(width), "height": int(height)}
        if marker in (0xD8, 0xD9):
            index += 2
            continue
        length = struct.unpack(">H", data[index + 2 : index + 4])[0]
        if length < 2:
            raise WorkerError("invalid_image", "JPEG segment length is invalid")
        index += 2 + length
    raise WorkerError("invalid_image", "JPEG has no SOF marker")


def probe_webp(data: bytes) -> Dict[str, int]:
    if len(data) < 30 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise WorkerError("invalid_image", "artifact is not a WEBP file")
    kind = data[12:16]
    if kind == b"VP8X":
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return {"width": width, "height": height}
    raise WorkerError("invalid_image", "unsupported WEBP variant")


def probe_image(data: bytes, expected: str) -> Dict[str, int]:
    if expected == "png":
        return probe_png(data)
    if expected == "jpeg":
        return probe_jpeg(data)
    if expected == "webp":
        return probe_webp(data)
    raise WorkerError("invalid_parameter", "unsupported image format %r" % expected[:16])


def probe_wav(data: bytes) -> Dict[str, float]:
    """Заголовок WAV: частота, каналы, битность, длительность из фактических кадров."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise WorkerError("invalid_audio", "artifact is not a WAV file")
    index = 12
    fmt: Dict[str, int] = {}
    data_bytes = 0
    while index + 8 <= len(data):
        chunk_id = data[index : index + 4]
        size = struct.unpack("<I", data[index + 4 : index + 8])[0]
        body = data[index + 8 : index + 8 + size]
        if chunk_id == b"fmt " and len(body) >= 16:
            audio_format, channels, rate, _byte_rate, _align, bits = struct.unpack("<HHIIHH", body[:16])
            fmt = {
                "audio_format": audio_format,
                "channels": channels,
                "sample_rate": rate,
                "bits": bits,
            }
        elif chunk_id == b"data":
            data_bytes = len(body)
            break
        index += 8 + size + (size % 2)
    if not fmt:
        raise WorkerError("invalid_audio", "WAV has no fmt chunk")
    if fmt["audio_format"] not in (1, 3, 0xFFFE):
        raise WorkerError("invalid_audio", "unsupported WAV codec %d" % fmt["audio_format"])
    if fmt["channels"] not in (1, 2):
        raise WorkerError("invalid_audio", "unsupported channel count %d" % fmt["channels"])
    if fmt["sample_rate"] < 8000 or fmt["sample_rate"] > 192000:
        raise WorkerError("invalid_audio", "unsupported sample rate %d" % fmt["sample_rate"])
    if fmt["bits"] not in (8, 16, 24, 32):
        raise WorkerError("invalid_audio", "unsupported sample width %d" % fmt["bits"])
    block = max(1, fmt["channels"] * fmt["bits"] // 8)
    frames = data_bytes // block
    if frames <= 0:
        raise WorkerError("invalid_audio", "WAV contains no audio frames")
    return {
        "sample_rate": fmt["sample_rate"],
        "channels": fmt["channels"],
        "bits": fmt["bits"],
        "frames": frames,
        "duration_seconds": round(frames / float(fmt["sample_rate"]), 6),
    }


def probe_mp4(data: bytes) -> Dict[str, object]:
    """Проверка ISO-BMFF: ftyp + moov (индекс) + mdat (данные)."""
    if len(data) < 32 or data[4:8] != b"ftyp":
        raise WorkerError("invalid_video", "artifact is not an MP4 file")
    if b"moov" not in data:
        raise WorkerError("invalid_video", "MP4 is missing the moov box")
    if b"mdat" not in data:
        raise WorkerError("invalid_video", "MP4 is missing the mdat box")
    brand = data[8:12].decode("ascii", "replace")
    return {"bytes": len(data), "container": "mp4", "brand": brand}


def make_png(width: int, height: int, rgb=(64, 96, 128)) -> bytes:
    """Минимальный валидный PNG (RGB, 8 бит) для mock-моделей и тестов."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    row = bytes(rgb) * width
    raw = b"".join(b"\x00" + row for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return _PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
