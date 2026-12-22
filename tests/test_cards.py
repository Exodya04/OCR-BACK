"""Varias credenciales en una foto: regiones por título, recortes enderezados y resumen del servicio."""

import cv2
import numpy as np

from cards import card_regions, crop_cards, orient
from ocr_layout import OcrPage
from schemas import DocumentType
from service import DocumentService, ProcessResult, summarize_many
from test_ocr_parsers import box, ine_front_page
from test_service_ocr import SETTINGS, FakeEngine, _sharp_card

BLUR = {"is_blurry": False, "laplacian_variance": 200.0, "threshold": 100.0, "reason": ""}


def _page(*lines, width=1600, height=1200, angle=0) -> OcrPage:
    return OcrPage(width=width, height=height, lines=list(lines), angle=angle)


def test_one_region_per_title_in_reading_order():
    page = _page(
        box("INSTITUTO NACIONAL ELECTORAL", 900, 700, 450, 30),
        box("LICENCIA PARA CONDUCIR", 400, 80, 240, 30),
        box("INSTITUTO NACIONAL ELECTORAL", 900, 120, 450, 30),
    )
    regions = card_regions(page)
    assert [r.document_type for r in regions] == [DocumentType.LICENCIA_CONDUCIR, DocumentType.INE, DocumentType.INE]
    ine = regions[1]
    # El título mide 0.56 del ancho de la INE: la credencial estimada mide ~800 px de ancho.
    assert 750 < ine.x1 - ine.x0 < 1000
    assert ine.x0 < 900 < 1350 < ine.x1
    lic = regions[0]
    assert lic.y1 - lic.y0 > lic.x1 - lic.x0  # la licencia es vertical


def test_a_sentence_that_mentions_the_title_is_not_a_card():
    page = _page(box("ESTA CREDENCIAL LA EMITE EL INSTITUTO NACIONAL ELECTORAL PARA VOTAR EN MEXICO", 100, 900, 1400, 30))
    assert card_regions(page) == []


def test_the_same_title_read_twice_is_one_card():
    page = _page(box("INSTITUTO NACIONAL ELECTORAL", 900, 120, 450, 30),
                 box("INSTITUTO NACIONAL ELECTORAL", 905, 125, 447, 27))
    assert len(card_regions(page)) == 1


def test_crops_come_from_the_full_resolution_photo_turned_like_the_ocr_page():
    photo = np.zeros((1600, 2400, 3), np.uint8)  # horizontal, el doble de la página que leyó el OCR
    photo[0:200, 0:300] = 255                    # esquina marcada
    turned = orient(photo, 90)
    assert turned.shape[:2] == (2400, 1600)
    page = _page(box("LICENCIA PARA CONDUCIR", 100, 100, 300, 30), width=800, height=1200, angle=90)
    (kind, crop), = crop_cards(photo, page, card_regions(page))
    assert kind == DocumentType.LICENCIA_CONDUCIR
    region = card_regions(page)[0]
    assert abs(crop.shape[1] - 2 * (region.x1 - region.x0)) <= 2


def _result(status, kind=None):
    from schemas.base import DocumentClassification as Classification
    classification = Classification(document_type=kind, side="anverso", is_legible=True, reason="") if kind else None
    return ProcessResult(status=status, backend="ocr", blur=BLUR, classification=classification, message="x")


def test_summary_status_and_message():
    ok = summarize_many([_result("ok", DocumentType.INE), _result("ok", DocumentType.INE)], BLUR)
    assert ok.status == "ok" and ok.message == "Se encontraron 2 documentos en la foto: 2 INE."
    mixed = summarize_many([_result("ok", DocumentType.LICENCIA_CONDUCIR), _result("ok", DocumentType.INE),
                            _result("rechazado")], BLUR)
    assert mixed.status == "con_observaciones"
    assert mixed.message == ("Se encontraron 3 documentos en la foto: 1 licencia para conducir y 1 INE. "
                             "1 no se pudo leer.")
    assert mixed.classification is None and mixed.data is None and len(mixed.documents) == 3
    bad = summarize_many([_result("rechazado"), _result("rechazado")], BLUR)
    assert bad.status == "rechazado"


class TwoCardsEngine(FakeEngine):
    """Primera lectura: la foto completa con dos títulos de INE. Las siguientes: cada recorte."""

    def read(self, image):
        self.calls += 1
        if self.calls == 1:
            return _page(box("INSTITUTO NACIONAL ELECTORAL", 300, 60, 450, 30),
                         box("INSTITUTO NACIONAL ELECTORAL", 300, 620, 450, 30), width=1600, height=1000)
        return self.page


async def test_service_returns_one_result_per_card():
    engine = TwoCardsEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert len(result.documents) == 2, result.message
    assert all(d.classification.document_type == DocumentType.INE for d in result.documents)
    assert result.message.startswith("Se encontraron 2 documentos")
    assert result.data is None


async def test_one_ine_on_the_photo_is_not_split():
    engine = FakeEngine(ine_front_page())
    result = await DocumentService(SETTINGS, ocr_engine=engine).process(_sharp_card())
    assert result.documents == [] and result.data is not None
