"""Varias credenciales en una foto: se ubican por su título impreso y se recortan.

Con estas fotos (plástico claro sobre una mesa con reflejos) el contorno del plástico no sale
completo ni por color ni por bordes; el título sí lo lee el OCR siempre. Su caja dice dónde está
la credencial: el título ocupa una fracción conocida del ancho y queda a una altura conocida.

Proporciones medidas en fotos reales (dic-2026), con margen para la perspectiva:
- INE: "INSTITUTO NACIONAL ELECTORAL" mide ~0.56 del ancho, empieza a ~0.34 del borde izquierdo
  y ~0.06 del alto debajo del borde de arriba. Credencial horizontal (ancho/alto 1.586).
- Licencia CDMX: "LICENCIA PARA CONDUCIR" mide ~0.54 del ancho, empieza a ~0.39 del borde izquierdo
  y ~0.10 del alto debajo del borde de arriba. Credencial vertical (alto/ancho 1.586).

Limitaciones: todas las credenciales de la foto deben tener el mismo giro (el OCR endereza la foto
completa), y el reverso de la INE (sin título) no se separa.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from ocr_layout import OcrLine, OcrPage, fold
from schemas import DocumentType

ID1_RATIO = 1.586  # ISO/IEC 7810 ID-1: 85.60 x 53.98 mm


@dataclass(frozen=True)
class _Layout:
    title: re.Pattern[str]
    title_width: float   # fracción del ancho de la credencial que ocupa el título
    title_left: float    # distancia del borde izquierdo al título, en fracción del ancho
    title_top: float     # distancia del borde de arriba al título, en fracción del alto
    portrait: bool


_LAYOUTS = {
    DocumentType.INE: _Layout(re.compile(r"INSTITUTO\s*NACIONAL\s*ELECTORAL"), 0.56, 0.34, 0.06, portrait=False),
    DocumentType.LICENCIA_CONDUCIR: _Layout(re.compile(r"LICENCIA\s*(?:PARA|DE)?\s*CONDUCIR"), 0.54, 0.39, 0.10, portrait=True),
}
# Margen alrededor de la credencial estimada: cubre la perspectiva sin meterse mucho en la vecina.
_MARGIN = 0.06


@dataclass(frozen=True)
class CardRegion:
    document_type: DocumentType
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)


def _region(kind: DocumentType, title: OcrLine, page: OcrPage) -> CardRegion:
    layout = _LAYOUTS[kind]
    width = (title.x1 - title.x0) / layout.title_width
    height = width * ID1_RATIO if layout.portrait else width / ID1_RATIO
    left = title.x0 - layout.title_left * width
    top = title.y0 - layout.title_top * height
    mx, my = _MARGIN * width, _MARGIN * height
    return CardRegion(kind, max(left - mx, 0), max(top - my, 0),
                      min(left + width + mx, page.width), min(top + height + my, page.height))


def _overlap(a: CardRegion, b: CardRegion) -> float:
    """Intersección entre el área de la menor (1.0 = una contiene a la otra)."""
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return 0.0 if w <= 0 or h <= 0 else w * h / min(a.area, b.area)


def card_regions(page: OcrPage) -> list[CardRegion]:
    """Una región por título de credencial encontrado, en coordenadas de `page`, en orden de lectura."""
    regions: list[CardRegion] = []
    for line in sorted(page.lines, key=lambda l: (l.y0, l.x0)):
        text = fold(line.text)
        for kind, layout in _LAYOUTS.items():
            # El título debe ser casi toda la caja: una frase larga que lo mencione no es un título.
            match = layout.title.search(text)
            if match and len(match.group(0)) >= 0.7 * len(text.strip()):
                candidate = _region(kind, line, page)
                if all(_overlap(candidate, r) < 0.5 for r in regions):
                    regions.append(candidate)
    return regions


# Giro que reproduce la imagen enderezada por PaddleOCR según el ángulo que reporta (medido).
_ROTATIONS = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


def orient(image: np.ndarray, angle: int) -> np.ndarray:
    code = _ROTATIONS.get(angle % 360)
    return image if code is None else cv2.rotate(image, code)


def crop_cards(document: np.ndarray, page: OcrPage, regions: list[CardRegion]) -> list[tuple[DocumentType, np.ndarray]]:
    """Recorta cada región de la foto a su resolución original (no de la imagen reducida que leyó el OCR)."""
    full = orient(document, page.angle)
    scale = full.shape[1] / page.width
    crops = []
    for r in regions:
        x0, y0, x1, y1 = (int(round(v * scale)) for v in (r.x0, r.y0, r.x1, r.y1))
        crop = full[max(y0, 0):y1, max(x0, 0):x1]
        if crop.size:
            crops.append((r.document_type, np.ascontiguousarray(crop)))
    return crops
