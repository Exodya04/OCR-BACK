"""Preparación de la imagen antes de enviarla a Claude: orientación, tamaño y base64."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError

MediaType = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]


@dataclass(frozen=True)
class PreparedImage:
    data_b64: str
    media_type: MediaType
    width: int
    height: int


def prepare_image(data: bytes, max_side: int = 2000, jpeg_quality: int = 90) -> PreparedImage:
    """Corrige orientación EXIF, limita el lado mayor y re-codifica como JPEG en base64.

    Re-codificar siempre a JPEG da un `media_type` confiable (no se confía en la extensión
    ni en el Content-Type del cliente) y mantiene el payload por debajo del límite de la API.
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
            width, height = img.size
    except UnidentifiedImageError as exc:
        raise ValueError("El archivo no es una imagen reconocible.") from exc

    return PreparedImage(
        data_b64=base64.b64encode(buffer.getvalue()).decode("ascii"),
        media_type="image/jpeg",
        width=width,
        height=height,
    )
