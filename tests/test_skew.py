"""Enderezado fino: ángulo de cada renglón, inclinación de la página y relectura del servicio."""

from dataclasses import replace

import numpy as np

from ocr_engine import polygon_angle
from ocr_layout import OcrPage
from preprocess import rotate_image
from service import DocumentService
from test_ocr_parsers import box, ine_front_page
from test_service_ocr import SETTINGS, FakeEngine, _sharp_card


def _tilted(page: OcrPage, angle: float) -> OcrPage:
    return OcrPage(width=page.width, height=page.height, lines=[replace(l, angle=angle) for l in page.lines])


def test_polygon_angle_follows_the_long_side_whatever_the_first_corner():
    flat = [[0, 0], [100, 0], [100, 20], [0, 20]]
    assert polygon_angle(flat) == 0.0
    a = np.radians(10)
    d, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    quad = [p.tolist() for p in (0 * d, 100 * d, 100 * d + 20 * n, 20 * n)]
    assert abs(polygon_angle(quad) - 10) < 0.01
    assert abs(polygon_angle(quad[1:] + quad[:1]) - 10) < 0.01  # empieza en otra esquina
    assert polygon_angle(None) == 0.0 and polygon_angle([[0, 0], [1, 1]]) == 0.0


def test_page_skew_is_the_median_of_long_lines_only():
    lines = [replace(box(f"RENGLON LARGO {i}", 10, 40 * i, 300, 20), angle=a) for i, a in enumerate((9, 10, 11, 40))]
    lines.append(replace(box("A", 10, 300, 20, 20), angle=-30))  # corto: no cuenta
    assert OcrPage(width=800, height=600, lines=lines).skew() == 10.5
    assert OcrPage(width=800, height=600, lines=lines[:2]).skew() == 0.0  # menos de 3: no se estima


def test_a_line_tilted_20_degrees_still_counts_as_long():
    # Su caja recta ya casi es cuadrada (300x120), pero el polígono mide 6 veces su grosor.
    lines = [replace(box(f"RENGLON {i}", 10, 150 * i, 300, 120), angle=20.0, elongation=6.0) for i in range(3)]
    assert OcrPage(width=800, height=600, lines=lines).skew() == 20.0


def test_rotate_image_keeps_the_corners():
    image = np.zeros((100, 200, 3), np.uint8)
    assert rotate_image(image, 90).shape[:2] == (200, 100)
    tilted = rotate_image(image, 10)
    assert tilted.shape[0] > 100 and tilted.shape[1] > 200


class TiltedOnceEngine(FakeEngine):
    """Primera lectura con el texto inclinado; después de girar la imagen, derecho."""

    def read(self, image):
        self.calls += 1
        return _tilted(self.page, 10.0) if self.calls == 1 else self.page


async def test_tilted_photo_is_turned_and_read_again():
    engine = TiltedOnceEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert engine.calls == 2
    assert result.status == "ok", result.issues
    assert result.quality["skew_corrected"] == 10.0


async def test_straight_photo_is_read_once():
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert engine.calls == 1 and result.quality["skew_corrected"] == 0.0


async def test_text_still_tilted_cannot_be_ok():
    engine = FakeEngine(_tilted(ine_front_page(), 8.0))
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert result.status == "con_observaciones"
    assert "texto_inclinado" in {i["code"] for i in result.issues}
