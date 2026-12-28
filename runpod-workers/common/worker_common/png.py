"""Проверка целостности PNG без внешних библиотек.

Приложению важно не просто «файл похож на PNG», а что все чанки целы:
битый CRC или отсутствие IDAT/IEND означает повреждённый артефакт, который
нельзя записывать в хранилище проекта.
"""

from __future__ import annotations

import zlib
from typing import Dict

from .errors import WorkerError

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def verify_png_integrity(data: bytes) -> Dict[str, int]:
    """Проверяет сигнатуру, CRC всех чанков, наличие IHDR/IDAT/IEND.

    Возвращает количество проверенных чанков и суммарный размер IDAT.
    """
    if not data.startswith(_PNG_SIGNATURE):
        raise WorkerError("invalid_image", "artifact is not a PNG file")

    index = len(_PNG_SIGNATURE)
    chunks = 0
    idat_bytes = 0
    seen_ihdr = False
    seen_iend = False

    while index + 8 <= len(data):
        length = int.from_bytes(data[index : index + 4], "big")
        kind = data[index + 4 : index + 8]
        body_start = index + 8
        body_end = body_start + length
        if body_end + 4 > len(data):
            raise WorkerError("invalid_image", "PNG chunk is truncated")
        body = data[body_start:body_end]
        expected_crc = int.from_bytes(data[body_end : body_end + 4], "big")
        actual_crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise WorkerError("invalid_image", "PNG chunk %r has a broken CRC" % kind.decode("latin-1"))
        if kind == b"IHDR":
            seen_ihdr = True
        elif kind == b"IDAT":
            idat_bytes += length
        elif kind == b"IEND":
            seen_iend = True
        chunks += 1
        index = body_end + 4
        if seen_iend:
            break

    if not seen_ihdr:
        raise WorkerError("invalid_image", "PNG has no IHDR chunk")
    if idat_bytes == 0:
        raise WorkerError("invalid_image", "PNG has no image data (IDAT)")
    if not seen_iend:
        raise WorkerError("invalid_image", "PNG is not terminated (no IEND)")
    return {"chunks": chunks, "idat_bytes": idat_bytes}
