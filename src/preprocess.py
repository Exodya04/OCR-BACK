"""Preparación local de la foto para OCR: recorte del documento y controles de calidad.

Todo con OpenCV, sin llamadas externas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("No se pudo decodificar la imagen (formato no soportado o archivo dañado).")
    return image


def _order_corners(points: np.ndarray) -> np.ndarray:
    """Ordena 4 puntos como: arriba-izq, arriba-der, abajo-der, abajo-izq."""
    points = points.reshape(4, 2).astype(np.float32)
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.array([points[np.argmin(total)], points[np.argmin(diff)],
                     points[np.argmax(total)], points[np.argmax(diff)]], dtype=np.float32)


def crop_document(image: np.ndarray, min_area_ratio: float = 0.2) -> tuple[np.ndarray, bool]:
    """Detecta el contorno del documento y corrige la perspectiva.

    Devuelve (imagen, recortado). Si no encuentra un cuadrilátero convincente, regresa la
    imagen original: es preferible a recortar mal.
    """
    height, width = image.shape[:2]
    scale = 800 / max(height, width)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    scale = min(scale, 1.0)

    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = min_area_ratio * small.shape[0] * small.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(contour) < min_area:
            break
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4:
            continue
        corners = _order_corners(approx) / scale
        tl, tr, br, bl = corners
        out_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        out_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if out_w < 50 or out_h < 50:
            continue
        target = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(corners, target)
        return cv2.warpPerspective(image, matrix, (out_w, out_h)), True
    return image, False


def resize_for_ocr(image: np.ndarray, target_long_side: int = 1600) -> np.ndarray:
    """Amplía imágenes pequeñas (el OCR pierde caracteres chicos) y reduce las enormes."""
    height, width = image.shape[:2]
    scale = target_long_side / max(height, width)
    if 0.9 <= scale <= 1.1:
        return image
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)


@dataclass(frozen=True)
class QualityReport:
    ok: bool
    glare_ratio: float
    short_side_px: int
    reasons: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def check_quality(document: np.ndarray, *, max_glare_ratio: float, min_short_side: int) -> QualityReport:
    """Reflejos (píxeles casi blancos y sin color) y resolución mínima del documento recortado."""
    hsv = cv2.cvtColor(document, cv2.COLOR_BGR2HSV)
    glare_mask = (hsv[..., 2] >= 245) & (hsv[..., 1] <= 30)
    # Se ignoran píxeles sueltos: un reflejo de flash es una mancha, no ruido.
    glare_mask = cv2.morphologyEx(glare_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    glare_ratio = float(glare_mask.mean())
    short_side = int(min(document.shape[:2]))

    reasons: list[str] = []
    if glare_ratio > max_glare_ratio:
        reasons.append(f"Reflejo excesivo: {glare_ratio:.1%} del documento está quemado (máx. {max_glare_ratio:.1%}).")
    if short_side < min_short_side:
        reasons.append(f"Resolución insuficiente: el documento mide {short_side}px de lado corto (mín. {min_short_side}px).")
    return QualityReport(ok=not reasons, glare_ratio=round(glare_ratio, 4), short_side_px=short_side, reasons=reasons)
