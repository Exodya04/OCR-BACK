"""Filtro de nitidez con la varianza del Laplaciano (OpenCV).

Idea: el Laplaciano resalta bordes; una imagen nítida tiene muchos bordes marcados y por
eso una varianza alta. Una imagen borrosa tiene bordes suaves y varianza baja.

La varianza depende de la resolución, así que antes de medir se normaliza la imagen a un
lado mayor fijo (`normalize_max_side`). Así el umbral es comparable entre fotos de celular
de 12 MP y escaneos pequeños. Calibra `threshold` con muestras reales de tu flujo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_THRESHOLD = 100.0
DEFAULT_NORMALIZE_MAX_SIDE = 1000
# Por debajo de esta desviación estándar de intensidad la imagen es prácticamente plana
# (lente tapado, foto en negro, hoja en blanco): no tiene sentido hablar de nitidez.
MIN_INTENSITY_STD = 8.0


@dataclass(frozen=True)
class BlurDiagnosis:
    is_blurry: bool
    laplacian_variance: float
    threshold: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


ImageInput = bytes | bytearray | np.ndarray | str | Path


def _load_gray(image: ImageInput) -> np.ndarray:
    """Devuelve la imagen en escala de grises (uint8) o lanza ValueError si no se puede leer."""
    if isinstance(image, np.ndarray):
        array = image
    elif isinstance(image, (bytes, bytearray)):
        buffer = np.frombuffer(bytes(image), dtype=np.uint8)
        array = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    else:
        # imdecode + fromfile en lugar de imread para soportar rutas con acentos en Windows.
        array = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)

    if array is None or array.size == 0:
        raise ValueError("No se pudo decodificar la imagen (formato no soportado o archivo dañado).")

    if array.ndim == 2:
        gray = array
    elif array.ndim == 3 and array.shape[2] == 4:
        gray = cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    elif array.ndim == 3 and array.shape[2] == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Forma de imagen no soportada: {array.shape}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def _normalize_size(gray: np.ndarray, max_side: int) -> np.ndarray:
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest == max_side or max_side <= 0:
        return gray
    scale = max_side / longest
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=interpolation)


def check_blur(
    image: ImageInput,
    threshold: float = DEFAULT_THRESHOLD,
    normalize_max_side: int = DEFAULT_NORMALIZE_MAX_SIDE,
) -> BlurDiagnosis:
    """Mide la nitidez de `image` y devuelve un diagnóstico.

    `image` puede ser bytes del archivo, un `np.ndarray` (BGR/gris) o una ruta.
    """
    gray = _normalize_size(_load_gray(image), normalize_max_side)

    intensity_std = float(gray.std())
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if intensity_std < MIN_INTENSITY_STD:
        return BlurDiagnosis(
            is_blurry=True,
            laplacian_variance=round(variance, 2),
            threshold=threshold,
            reason=(
                f"Imagen casi uniforme (desv. estándar {intensity_std:.1f}); "
                "parece vacía, en negro o sobreexpuesta."
            ),
        )

    if variance < threshold:
        return BlurDiagnosis(
            is_blurry=True,
            laplacian_variance=round(variance, 2),
            threshold=threshold,
            reason=(
                f"Varianza del Laplaciano {variance:.1f} < umbral {threshold:.1f}: "
                "bordes difusos, probable desenfoque o movimiento."
            ),
        )

    return BlurDiagnosis(
        is_blurry=False,
        laplacian_variance=round(variance, 2),
        threshold=threshold,
        reason=f"Varianza del Laplaciano {variance:.1f} >= umbral {threshold:.1f}: imagen nítida.",
    )
