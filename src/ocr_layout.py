"""Tipos del resultado de OCR y utilidades de posición (independientes del motor)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float
    # Inclinación del renglón en grados (0 = horizontal; positivo = baja hacia la derecha).
    # La caja x0..y1 es recta; el ángulo sale del polígono que da el detector.
    angle: float = 0.0
    # Largo / grosor del polígono (0.0 si el motor no da polígono: entonces se usa la caja recta).
    elongation: float = 0.0

    @property
    def is_long(self) -> bool:
        """Renglón al menos 2.5 veces más largo que alto: su ángulo es confiable (en uno corto es ruido)."""
        ratio = self.elongation or (self.x1 - self.x0) / max(self.height, 1)
        return ratio >= 2.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class OcrPage:
    width: int
    height: int
    lines: list[OcrLine] = field(default_factory=list)
    # Giro que aplicó el motor para enderezar la foto (0, 90, 180, 270) y la imagen ya enderezada:
    # las cajas están en las coordenadas de esa imagen, no en las de la foto original.
    angle: int = 0
    image: Any = field(default=None, repr=False, compare=False)

    def skew(self) -> float:
        """Inclinación del texto de la página: mediana del ángulo de los renglones largos.

        Solo cuentan renglones largos (`OcrLine.is_long`) con confianza aceptable. Con menos de 3
        no se estima (0.0).
        """
        angles = sorted(l.angle for l in self.lines if l.is_long and l.confidence >= 0.5)
        if len(angles) < 3:
            return 0.0
        mid = len(angles) // 2
        return angles[mid] if len(angles) % 2 else (angles[mid - 1] + angles[mid]) / 2

    def sorted_lines(self) -> list[OcrLine]:
        """Orden de lectura: por renglón (y) y luego de izquierda a derecha."""
        return sorted(self.lines, key=lambda l: (round(l.cy / max(l.height, 1)), l.x0))

    def rows(self) -> list[str]:
        """Une en un solo texto las cajas que están en el mismo renglón (útil para la MRZ)."""
        rows: list[list[OcrLine]] = []
        for line in sorted(self.lines, key=lambda l: l.cy):
            if rows and abs(rows[-1][-1].cy - line.cy) < 0.5 * max(line.height, rows[-1][-1].height):
                rows[-1].append(line)
            else:
                rows.append([line])
        return ["".join(l.text for l in sorted(row, key=lambda l: l.x0)) for row in rows]

    def full_text(self) -> str:
        return "\n".join(l.text for l in self.sorted_lines())


def fold(text: str) -> str:
    """Mayúsculas sin acentos, para comparar etiquetas ('SECCIÓN' == 'SECCION')."""
    decomposed = unicodedata.normalize("NFKD", text.upper())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def find_label(page: OcrPage, pattern: str) -> OcrLine | None:
    """Primera caja (en orden de lectura) cuyo texto contiene la etiqueta `pattern` (regex)."""
    regex = re.compile(pattern)
    return next((l for l in page.sorted_lines() if regex.search(fold(l.text))), None)


def text_after_label(line: OcrLine, pattern: str) -> str:
    """Lo que viene después de la etiqueta dentro de la misma caja ('CURP PELJ...' → 'PELJ...')."""
    match = re.search(pattern, fold(line.text))
    return line.text[match.end():].strip(" :.-") if match else ""


def value_near(
    page: OcrPage, label: OcrLine, *, right: bool = True, below: bool = True, exclude: str | None = None
) -> OcrLine | None:
    """Caja de valor junto a una etiqueta: a la derecha en el mismo renglón o justo debajo.

    `exclude` (regex) descarta cajas que en realidad son otras etiquetas.
    """
    tolerance = max(label.height, 1)
    skip = re.compile(exclude) if exclude else None
    candidates = [l for l in page.lines if l is not label and not (skip and skip.search(fold(l.text)))]
    if right:
        same_row = [l for l in candidates if abs(l.cy - label.cy) < 0.6 * tolerance and l.x0 >= label.x1 - tolerance]
        if same_row:
            return min(same_row, key=lambda l: l.x0)
    if below:
        under = [l for l in candidates if l.y0 >= label.y1 - 0.3 * tolerance and l.y0 - label.y1 < 2.5 * tolerance
                 and abs(l.x0 - label.x0) < 4 * tolerance]
        if under:
            return min(under, key=lambda l: l.y0)
    return None


def lines_between(page: OcrPage, top: OcrLine, bottom: OcrLine | None, *, max_lines: int) -> list[OcrLine]:
    """Cajas en la columna de `top`, debajo de ella y arriba de `bottom` (p. ej. el bloque NOMBRE)."""
    tolerance = max(top.height, 1)
    limit = bottom.y0 if bottom else top.y1 + (max_lines + 1) * 1.8 * tolerance
    column = [l for l in page.lines if l is not top and l.cy > top.y1 - 0.2 * tolerance and l.cy < limit
              and abs(l.x0 - top.x0) < 3 * tolerance]
    return sorted(column, key=lambda l: l.cy)[:max_lines]
