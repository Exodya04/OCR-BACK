"""Servicio en modo OCR con un motor falso (no carga PaddleOCR)."""

from dataclasses import replace

import cv2
import numpy as np

from config import Settings
from ocr_layout import OcrPage
from service import DocumentService
from test_ocr_parsers import ine_front_page

SETTINGS = Settings(
    api_key=None, model="claude-opus-5-5", effort="medium", max_tokens=16000, refusal_fallback=False,
    blur_threshold=100.0, blur_normalize_max_side=1000, image_max_side=2000, max_upload_bytes=10_000_000,
    extractor_backend="ocr",
)


class FakeEngine:
    def __init__(self, page: OcrPage) -> None:
        self.page = page
        self.calls = 0

    def read(self, image):
        self.calls += 1
        return self.page


def _jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


def _sharp_card() -> bytes:
    rng = np.random.default_rng(1)
    img = (rng.integers(0, 2, size=(50, 80)) * 200 + 20).astype(np.uint8)
    img = cv2.resize(img, (1600, 1000), interpolation=cv2.INTER_NEAREST)
    return _jpeg(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))


async def test_ocr_flow_ok():
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert result.backend == "ocr"
    assert result.status == "ok", result.issues
    assert result.data["curp"].startswith("PELJ")


async def test_blurry_image_never_reaches_ocr():
    blurred = cv2.GaussianBlur(cv2.imdecode(np.frombuffer(_sharp_card(), np.uint8), cv2.IMREAD_COLOR), (0, 0), 15)
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_jpeg(blurred))
    assert result.status == "rechazado"
    assert engine.calls == 0


async def test_glare_is_rejected():
    img = cv2.imdecode(np.frombuffer(_sharp_card(), np.uint8), cv2.IMREAD_COLOR)
    cv2.circle(img, (800, 500), 260, (255, 255, 255), -1)   # mancha de flash
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(replace(SETTINGS, max_glare_ratio=0.04), ocr_engine=engine).process(_jpeg(img))
    assert result.status == "rechazado"
    assert "Reflejo" in result.message
    assert engine.calls == 0


async def test_low_confidence_becomes_warning():
    engine = FakeEngine(ine_front_page(name_conf=0.3))
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert result.status == "con_observaciones"
    assert any(i["code"] == "ocr_baja_confianza" and i["field"] == "nombre" for i in result.issues)
