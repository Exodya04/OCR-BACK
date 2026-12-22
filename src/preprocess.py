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


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Gira `angle` grados (positivo = contra las manecillas) sin recortar las esquinas.

    El lienzo crece para que quepa todo; el borde nuevo repite el de la foto para no crear
    un contorno falso que confunda al recorte o al OCR.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(round(height * sin + width * cos)), int(round(height * cos + width * sin))
    matrix[0, 2] += new_w / 2 - width / 2
    matrix[1, 2] += new_h / 2 - height / 2
    return cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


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


# --------------------------------------------------------------------------- licencia: fondo, QR y firma

def suppress_background_pattern(image: np.ndarray) -> np.ndarray:
    """Aclara las grecas de color del fondo (rosa, morado, dorado, verde) antes del OCR.

    Se lee solo el canal de brillo (V = el mayor de R, G y B): un color pastel tiene al menos un
    canal alto y queda casi blanco; el texto, negro o gris, es oscuro en los tres y sigue oscuro.
    Con una licencia real (dic-2026) esto leyó con confianza 0.97-1.00 las etiquetas, fechas y folio
    de la zona de las grecas, que en color salían con 0.2-0.4. Se probó antes blanquear con una
    máscara de color claro: se comía las etiquetas grises sobre el rosa.

    Devuelve una imagen gris en 3 canales. Afecta también a la foto del titular, que el OCR no
    necesita: úsese solo para leer, nunca para guardar ni mostrar la imagen.
    """
    return cv2.cvtColor(image.max(axis=2), cv2.COLOR_GRAY2BGR)


Box = tuple[float, float, float, float]


def detect_qr(image: np.ndarray, region: Box = (0.5, 0.6, 1.0, 1.0)) -> bool:
    """¿Hay un código QR en la región (fracciones x0, y0, x1, y1 de la imagen; por omisión abajo a la derecha)?

    Solo lo localiza: no lo decodifica, para no sacar más datos personales de los que se piden.
    """
    crop = _crop(image, region)
    if crop.size == 0:
        return False
    # El detector es sensible a la escala: con la licencia leída a 2400 px el QR real se encontró
    # siempre a media resolución y a veces a resolución completa (4 fotos, dic-2026).
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scales = [gray, cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)]
    for detector in (cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco()):
        for candidate in scales:
            found, points = detector.detect(candidate)
            if found and points is not None:
                return True
    return False


def detect_signature(image: np.ndarray, text_boxes: list[Box], region: Box = (0.0, 0.72, 0.5, 1.0),
                     *, min_ink_ratio: float = 0.004, min_span: float = 0.15) -> bool:
    """¿Hay firma (trazo a mano) en la región, abajo a la izquierda por omisión?

    Cuenta la tinta oscura que queda tras quitar las grecas y tapar las cajas de texto del OCR.
    Pide un mínimo de tinta y que algún trazo abarque al menos `min_span` del ancho de la región:
    así no cuentan los puntos sueltos ni una letra que el OCR no detectó.
    TODO: verificar tipo — umbrales calibrados solo con imágenes sintéticas; revisar con licencias reales.
    """
    height, width = image.shape[:2]
    x0, y0 = int(region[0] * width), int(region[1] * height)
    crop = _crop(suppress_background_pattern(image), region)
    if crop.size == 0:
        return False
    ink = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 110).astype(np.uint8)
    for bx0, by0, bx1, by1 in text_boxes:
        ink[max(int(by0) - y0, 0):max(int(by1) - y0, 0), max(int(bx0) - x0, 0):max(int(bx1) - x0, 0)] = 0
    if ink.mean() < min_ink_ratio:
        return False
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))  # une los cortes del trazo
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    return any(stats[i, cv2.CC_STAT_WIDTH] >= min_span * crop.shape[1] for i in range(1, count))


def _crop(image: np.ndarray, region: Box) -> np.ndarray:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = region
    return image[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)]