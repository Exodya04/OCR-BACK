"""Adaptador de PaddleOCR (3.x). El resto del código solo conoce `OcrPage`/`OcrLine`.

Para cambiar de motor (Tesseract, EasyOCR, docTR...) basta otra clase con el mismo
método `read(image) -> OcrPage`.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Protocol

import numpy as np

from ocr_layout import OcrLine, OcrPage

logger = logging.getLogger(__name__)

# Evita que PaddleX consulte en cada arranque qué fuente de modelos está disponible.
os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")


def polygon_geometry(poly: object) -> tuple[float, float]:
    """(inclinación en grados -90..90 del lado largo, lado largo / lado corto) de un polígono de 4 puntos.

    Sin polígono válido: (0.0, 0.0). La proporción se toma del polígono y no de la caja recta,
    porque la caja de un renglón inclinado 20° ya no se ve alargada.
    """
    if poly is None:
        return 0.0, 0.0
    points = np.asarray(poly, dtype=float)
    if points.shape != (4, 2):
        return 0.0, 0.0
    first, second = points[1] - points[0], points[2] - points[1]
    long_edge, short_edge = (first, second) if np.hypot(*first) >= np.hypot(*second) else (second, first)
    angle = float(np.degrees(np.arctan2(long_edge[1], long_edge[0])))
    elongation = float(np.hypot(*long_edge) / max(np.hypot(*short_edge), 1e-6))
    return (angle + 90) % 180 - 90, elongation


def polygon_angle(poly: object) -> float:
    return polygon_geometry(poly)[0]


class OcrEngine(Protocol):
    def read(self, image: np.ndarray) -> OcrPage: ...


class PaddleOcrEngine:
    """PaddleOCR en CPU. La primera vez descarga sus modelos y luego trabaja sin red.

    Modelos por defecto: PP-OCRv5 "mobile" (detección + reconocimiento latino, incluye español).
    Medido en una laptop de 12 hilos con oneDNN: ~2 s por imagen; los "medium"/"server"
    de PP-OCRv6 tardan varias veces más.

    oneDNN (`enable_mkldnn`) acelera ~5x en CPU, pero con paddlepaddle 3.3.x falla en
    Windows ("ConvertPirAttribute2RuntimeAttribute not support"); por eso pyproject fija 3.2.2.
    """

    def __init__(
        self,
        lang: str = "es",
        det_model: str | None = "PP-OCRv5_mobile_det",
        rec_model: str | None = "latin_PP-OCRv5_mobile_rec",
        enable_mkldnn: bool = True,
    ) -> None:
        from paddleocr import PaddleOCR  # import tardío: carga pesada

        options: dict[str, object] = dict(
            use_doc_orientation_classify=True,   # endereza fotos giradas 90/180/270°
            use_doc_unwarping=False,             # el recorte con OpenCV ya corrige la perspectiva
            use_textline_orientation=True,       # renglones de cabeza
            enable_mkldnn=enable_mkldnn,
        )
        if det_model and rec_model:
            options.update(text_detection_model_name=det_model, text_recognition_model_name=rec_model)
        else:
            options["lang"] = lang  # PaddleOCR elige los modelos por idioma
        self._ocr = PaddleOCR(**options)
        # El predictor no es seguro para usarse desde varios hilos a la vez.
        self._lock = threading.Lock()

    def read(self, image: np.ndarray) -> OcrPage:
        with self._lock:
            results = self._ocr.predict(image)
        page = OcrPage(width=int(image.shape[1]), height=int(image.shape[0]), image=image)
        for result in results:
            # Con `use_doc_orientation_classify` PaddleOCR endereza la foto (90/180/270°) y las cajas
            # quedan en la imagen enderezada: se guarda esa imagen y su ángulo.
            pre = result.get("doc_preprocessor_res") if hasattr(result, "get") else None
            oriented = pre.get("output_img") if pre is not None and hasattr(pre, "get") else None
            if isinstance(oriented, np.ndarray):
                # PaddleOCR la devuelve en RGB; el resto del código trabaja en BGR (OpenCV).
                page.image = np.ascontiguousarray(oriented[..., ::-1])
                page.height, page.width = (int(v) for v in oriented.shape[:2])
                page.angle = int(pre.get("angle", 0) or 0)
            texts = result["rec_texts"]
            scores = result["rec_scores"]
            boxes = result["rec_boxes"]   # [x_min, y_min, x_max, y_max] por renglón
            polys = result.get("rec_polys") if hasattr(result, "get") else None
            if polys is None or len(polys) != len(boxes):
                polys = [None] * len(boxes)
            for text, score, box, poly in zip(texts, scores, boxes, polys):
                if not str(text).strip():
                    continue
                x0, y0, x1, y1 = (float(v) for v in box)
                angle, elongation = polygon_geometry(poly)
                page.lines.append(OcrLine(text=str(text), confidence=float(score), x0=x0, y0=y0, x1=x1, y1=y1,
                                          angle=angle, elongation=elongation))
        logger.debug("PaddleOCR leyó %d renglones", len(page.lines))
        return page
